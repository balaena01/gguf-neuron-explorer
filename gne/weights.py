"""GGUF の重み読み出し(推論なし)。設計書 §6.1。

メタデータとテンソル情報は軽い読み手(gguf_fast.FastGGUF)で読み、テンソルは mmap から必要な層だけを読む。
numpy の形状は ggml の ne を逆順にしたもの(§5.4): blk.L.ffn_down.weight は (n_embd, n_ff)。
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader

from .gguf_fast import FastGGUF, first_shard
from .quant import can_dequantize, dequantize

_NATIVE_TYPES = {GGMLQuantizationType.F32, GGMLQuantizationType.F16}


def dequantizable(qtype: GGMLQuantizationType) -> bool:
    """dequantize できる型か(F32/F16 は numpy がそのまま扱う。他は gguf-py か libggml)。"""
    return qtype in _NATIVE_TYPES or can_dequantize(qtype)


def _raw_f32(tensor) -> np.ndarray:
    """保存されたままの値を float32 に(prism.hadamard の回転は戻さない)。"""
    qtype = tensor.tensor_type
    if qtype == GGMLQuantizationType.F32:
        return np.asarray(tensor.data, dtype=np.float32)
    if qtype == GGMLQuantizationType.F16:
        return np.asarray(tensor.data).astype(np.float32)
    if not can_dequantize(qtype):
        raise NotImplementedError(
            f"{tensor.name}: 量子化型 {qtype.name} は dequantize できません。"
            " F16 / Q8_0 版の GGUF を用意してください。"
        )
    return dequantize(tensor.data, qtype)


def tensor_to_f32(tensor) -> np.ndarray:
    """ReaderTensor を float32 の numpy 配列にする。形状は (ne[-1], ..., ne[0])。prism.hadamard で入力の軸を回して保存した重み
    (tensor.hdmd がある、hadamard.py)は、元の向き W = W_f · H · D(· P)に戻して返す(列がニューロン、列の区切りがヘッド)。"""
    mat = _raw_f32(tensor)
    h = getattr(tensor, "hdmd", None)
    return h.to_true(tensor.name, mat) if h is not None else mat


EXPERT_CACHE_BYTES = 1 << 30           # 専門家ごとに dequantize した行列を覚えておく上限(CHANGE-05 §I)


def _safe(nrm: np.ndarray) -> np.ndarray:
    """単位ベクトルにするときの割る数。書き込みが全部 0 のニューロン(使われない専門家に多い)は 0 のままにする。"""
    return np.where(nrm > 0, nrm, 1.0).astype(np.float32)


def _slab_to_f32(tensor, e: int) -> np.ndarray:
    """3D のテンソル(numpy (n_expert, rows, …))の [e] だけを float32 にする。"""
    qtype = tensor.tensor_type
    part = np.asarray(tensor.data[e])
    h = getattr(tensor, "hdmd", None)
    if qtype in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
        out = part.astype(np.float32)
        return h.to_true(tensor.name, out) if h is not None else out
    if not can_dequantize(qtype):
        raise NotImplementedError(f"{tensor.name}: 量子化型 {qtype.name} は dequantize できません")
    out = dequantize(part, qtype)
    h = getattr(tensor, "hdmd", None)                 # 専門家の行列も入力の軸で回してある(prism.hadamard)
    return h.to_true(tensor.name, out) if h is not None else out


@dataclass
class ModelMeta:
    path: Path
    model_id: str
    name: str                      # general.name
    arch: str                      # general.architecture
    n_layer: int                   # {arch}.block_count
    n_embd: int                    # {arch}.embedding_length
    n_ff: int                      # {arch}.feed_forward_length(層ごとの配列なら層 0 の値)
    n_ff_per_layer: list[int] | None
    n_vocab: int
    n_expert: int                  # 0 なら dense
    has_post_ffn_norm: bool        # blk.L.post_ffw_norm.weight の有無 → 等価性の警告(§2.1)
    ffn_down_scale: dict[int, float] | None   # blk.L.ffn_down.scale(BitNet 系)
    tied_output: bool              # output.weight が無く token_embd を使う
    chat_template: str | None
    ffn_down_qtype: str            # 量子化型名
    file_size: int

    def n_ff_at(self, L: int) -> int:
        return self.n_ff_per_layer[L] if self.n_ff_per_layer else self.n_ff


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-") or "model"


def compute_model_id(path: Path, name: str, size: int | None = None) -> str:
    """general.name + ファイルサイズ + 先頭 1MB の hash(§6.4)。分割 GGUF は全ファイルの合計サイズ。"""
    size = path.stat().st_size if size is None else size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return f"{_slug(name)}-{h.hexdigest()[:10]}"


class Weights:
    def __init__(self, path: str | Path, *, cache_layers: int = 2):
        self.path = first_shard(path)
        self.gguf = FastGGUF(self.path)
        self._reader: GGUFReader | None = None
        self._tensors = {t.name: t for t in self.gguf.tensors}
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_layers = cache_layers
        self._norms: dict[int, np.ndarray] = {}
        self.meta = self._read_meta()
        # 同じ層を 2 回実行する arch(sensenova_loop): 2 回目の層の名前で、重みを持つ層のテンソルを引けるようにする(loop.py)。
        # 2 回目の名前を持つ llama.cpp(回ごとの名前)を使うときは、per_visit_names を立てる(LoRA の名前を写し替えない)
        from .loop import elastic_plan_of, plan_of
        self.loop = plan_of(self.field, self.meta.arch)
        self.elastic_loop = elastic_plan_of(self.field, self.meta.arch)
        # Inkling 2(inkling.py): 層の並びだけを読む。重みの中身を読む処理(ニューロン・専門家・ヘッド・出力層)は止める
        from .inkling import plan_of as inkling_plan_of
        self.inkling = inkling_plan_of(self.field, self.meta.arch)
        # prism.hadamard(hadamard.py): 入力の軸を回して保存した重みに印を付ける(tensor_to_f32 が元の向きに戻す)
        from .hadamard import Hadamard
        self.hadamard = Hadamard.from_fields(self.field, self.meta.arch)
        if self.hadamard is not None:
            import dataclasses
            for name in self.hadamard.folded:
                t = self._tensors.get(name)
                if t is not None:
                    self._tensors[name] = dataclasses.replace(t, hdmd=self.hadamard)
        self.per_visit_names = False
        if self.loop is not None:
            for name, t in list(self._tensors.items()):
                m = re.match(r"blk\.(\d+)\.(.+)$", name)
                if m and self.loop.visit(int(m.group(1))) == 1:
                    self._tensors.setdefault(f"blk.{int(m.group(1)) + self.loop.shift}.{m.group(2)}", t)

    # --- metadata -------------------------------------------------------------------------------

    def _internal(self, what: str) -> None:
        """重みの中身を読む前に呼ぶ。Inkling 2 では止める(inkling.py)。ほかのモデルでは何もしない。"""
        if self.inkling is not None:
            from .inkling import refuse
            raise refuse(self.inkling, what)

    @property
    def reader(self) -> GGUFReader:
        """gguf-py の GGUFReader(全フィールドを読む、遅い)。bake で全メタデータを写すときだけ使う。"""
        self._internal("GGUF の書き直し(bake)")
        if self.gguf.is_split:
            raise NotImplementedError(f"{self.path.name} は分割 GGUF なので焼き込めません。LoRA を使うか、llama-gguf-split --merge で 1 つにしてください")
        if self._reader is None:
            self._reader = GGUFReader(self.path)
        return self._reader

    def field(self, key: str, default=None):
        return self.gguf.get(key, default)

    def _read_meta(self) -> ModelMeta:
        arch = self.field("general.architecture")
        if arch is None:
            raise ValueError(f"{self.path}: general.architecture がありません")
        name = self.field("general.name") or self.path.stem
        n_layer = int(self.field(f"{arch}.block_count"))
        n_loops_val = self.field(f"{arch}.num_loops")
        if (n_loops_val is not None and int(n_loops_val) == 2
                and self.field(f"{arch}.loop.count") is None
                and self.field(f"{arch}.mhc.layer_kinds") is None):
            n_layer = n_layer * int(n_loops_val)
        n_embd = int(self.field(f"{arch}.embedding_length"))
        ff = self.field(f"{arch}.feed_forward_length")
        if ff is None:                       # 全層 MoE で feed_forward_length を持たない arch(qwen4exp)
            ff = self.field(f"{arch}.expert_feed_forward_length", 0)
        if isinstance(ff, list):
            n_ff_per_layer = [int(x) for x in ff]
            if len(n_ff_per_layer) * 2 == n_layer:
                n_ff_per_layer = n_ff_per_layer * 2
            n_ff = n_ff_per_layer[0]
        else:
            n_ff_per_layer, n_ff = None, int(ff)
        n_vocab = self.gguf.array_len.get("tokenizer.ggml.tokens", 0)

        scales = {}
        for L in range(n_layer):
            t = self._tensors.get(f"blk.{L}.ffn_down.scale")
            if t is not None:
                scales[L] = float(np.asarray(tensor_to_f32(t)).reshape(-1)[0])

        down0 = self._tensors.get("blk.0.ffn_down.weight") or next(
            (t for n, t in self._tensors.items() if n.endswith("ffn_down.weight")), None) or next(
            (t for n, t in self._tensors.items() if n.endswith("ffn_down_exps.weight")), None)   # 全層 MoE のモデル

        return ModelMeta(
            path=self.path,
            model_id=compute_model_id(self.path, name, self.gguf.n_bytes),
            name=name,
            arch=arch,
            n_layer=n_layer,
            n_embd=n_embd,
            n_ff=n_ff,
            n_ff_per_layer=n_ff_per_layer,
            n_vocab=n_vocab,
            n_expert=int(self.field(f"{arch}.expert_count", 0) or 0),
            has_post_ffn_norm=any(f"blk.{L}.post_ffw_norm.weight" in self._tensors for L in range(n_layer)),
            ffn_down_scale=scales or None,
            tied_output="output.weight" not in self._tensors,
            chat_template=self.field("tokenizer.chat_template"),
            ffn_down_qtype=down0.tensor_type.name if down0 is not None else "missing",
            file_size=self.gguf.n_bytes,
        )

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    @property
    def n_main(self) -> int:
        """推論の本流で実行される層の数。MTP(nextn)の層は GGUF の block_count に入る(Qwen3.5 の MTP つきの GGUF は 24 + 1 層)が、
        本流では実行されない(llama.cpp の llama_model_n_layer も数えない)。同じ層を 2 回実行する arch は block_count が実行順の層の数。"""
        n = self.meta.n_layer
        k = int(self.field(f"{self.meta.arch}.nextn_predict_layers", 0) or 0)
        mtp = [L for L in range(n) if f"blk.{L}.nextn.eh_proj.weight" in self._tensors]
        return min([n - k] + mtp)

    def tensor(self, name: str):
        self._internal("重みの中身を読む処理")
        t = self._tensors.get(name)
        if t is None:
            raise KeyError(f"{self.path.name}: テンソル {name} がありません")
        return t

    def check_arch(self) -> list[str]:
        """警告メッセージ一覧(§12 のマトリクスに対応)。"""
        m, out = self.meta, []
        if self.inkling is not None:                 # Inkling 2(inkling.py): 構造の説明と、止まる機能のことだけを出す
            return [self.inkling.summary(),
                    "gne は、このモデルでは読み込み・情報・マップ・会話だけを扱います。残差・ヘッド・ニューロン・専門家を測る処理と、"
                    "control vector・LoRA・焼き込みで中を書き換える処理は、理由を書いて止めます(docs/inkling2.md)"]
        pf = [li.index for li in self.arch.layers if li.post_norm_ffn or li.has_post_ffn_norm]
        pm = [li.index for li in self.arch.layers if li.post_norm_mixer not in ("", "?")]
        pu = [li.index for li in self.arch.layers if li.post_norm_mixer == "?"]
        if pf:
            nm = sorted({li.post_norm_ffn if li.post_norm_ffn not in ("", "?") else "post_ffw_norm" for li in self.arch.layers
                         if li.post_norm_ffn or li.has_post_ffn_norm})
            out.append(f"MLP の出力のあとに正規化({', '.join(nm)})があります({len(pf)} 層): ニューロンの add は方向を足す働きはしますが、残差には正規化を"
                       "通った分が入るので「ニューロン n を押した」とは等価ではありません。ニューロン・MLP 全体の射影と ablate は、正規化を"
                       "補正して当てます(書き込みから normalize(γ⊙r̂) を引く。--no-proj-correction で v0.8.x と同じ計算)")
        if pm:
            nm = sorted({li.post_norm_mixer for li in self.arch.layers if li.post_norm_mixer not in ("", "?")})
            out.append(f"注意(混ぜる層)の出力のあとに正規化({', '.join(nm)})があります({len(pm)} 層): ヘッド・注意全体の射影は、正規化を補正して"
                       "当てます(s=1 で方向の成分をちょうど取り除く。ほかの s では比例せず、大きな s では頭打ち。--no-proj-correction で v0.8.x と"
                       "同じ計算)。書き込みの量での順位づけ(--rank writes・heads writes)は実行しません。代わりに --rank causal を使ってください"
                       "(点数の補正が入るまでの扱いです)")
        if pu:
            out.append(f"層 {', '.join(map(str, pu[:6]))}{' …' if len(pu) > 6 else ''} の post_attention_norm が、注意の出力のあとの正規化か"
                       "MLP の手前の正規化か、この arch では確かめていません(configs/arch/residual_writers.yaml の output_norm に無い)")
        if m.n_expert or any(n.endswith("ffn_down_exps.weight") for n in self._tensors):
            out.append(f"MoE(n_expert={m.n_expert}): 専門家のニューロンは L:Ee:Nn の形。add は「書き込み方向の押し」で、"
                       "専門家が選ばれたときだけ効く本当のニューロン押しは gain(CHANGE-05 §C)")
        if m.ffn_down_scale:
            out.append("ffn_down.scale があります(BitNet 系): raw dose に係数 s を掛けます")
        hc = int(self.field(f"{m.arch}.hyper_connection.count", 0) or 0)
        if hc:
            out.append(f"残差が {hc} 本の流れです(hyper-connections): 残差は流れの平均で読みます")
        from .engine import NO_CVEC
        if m.arch in NO_CVEC:
            out.append(f"{m.arch} のグラフは control vector を読みません: add と方向の押し方は使えません。gain・射影(proj)は LoRA で動きます")
        if self.loop is not None:
            lp = self.loop
            out.append(f"層 {lp.lo1}〜{lp.lo2 - 1} を 2 回続けて実行します(実行順の層 {lp.lo2}〜{lp.hi2 - 1} は、層 {lp.lo1}〜{lp.lo2 - 1} の"
                       "重みをもう一度使う 2 回目)。重みの書き換え(LoRA・焼き込み)は両方の回に効きます。各回の中では残差が 2 本の流れなので、"
                       "残差は 2 本の平均で読みます")
        if self.elastic_loop is not None:
            elp = self.elastic_loop
            out.append(f"{elp.summary()}。繰り返しブロック blk.{elp.rec_start}〜{elp.rec_end - 1} への LoRA・焼き込みは全 K ループに共有適用されます")
        try:
            qtype = GGMLQuantizationType[m.ffn_down_qtype]
            if not dequantizable(qtype):
                out.append(f"ffn_down の量子化型 {m.ffn_down_qtype} は dequantize できません: F16 / Q8_0 版を用意してください")
        except KeyError:
            out.append(f"ffn_down.weight が見つからないか型が不明です({m.ffn_down_qtype})")
        missing = [L for L in range(m.n_layer) if f"blk.{L}.ffn_down.weight" not in self._tensors
                   and f"blk.{L}.ffn_down_exps.weight" not in self._tensors]          # MoE の層は ffn_down_exps
        if missing:
            out.append(f"ffn_down.weight が無い層: {missing[:8]}{' …' if len(missing) > 8 else ''}")
        return out

    # --- ffn_down -------------------------------------------------------------------------------

    def stored(self, L: int) -> int:
        """層 L の重みを持つ層の番号(同じ層を 2 回実行する arch の 2 回目の層は 1 回目の層、ほかは L)。"""
        return self.loop.stored(L) if self.loop is not None else int(L)

    def down_matrix(self, L: int) -> np.ndarray:
        """W_down (n_embd, n_ff) float32。ニューロン n の書き込み方向は [:, n]。"""
        self._internal("MLP のニューロンの重みを読む処理")
        L = self.stored(L)
        if L in self._cache:
            self._cache.move_to_end(L)
            return self._cache[L]
        t = self.tensor(f"blk.{L}.ffn_down.weight")
        mat = tensor_to_f32(t)
        expected = (self.meta.n_embd, self.meta.n_ff_at(L))
        if mat.shape != expected:
            raise ValueError(f"blk.{L}.ffn_down.weight の形状 {mat.shape} が期待値 {expected} と違います(§5.4)")
        self._cache[L] = mat
        while len(self._cache) > self._cache_layers:
            self._cache.popitem(last=False)
        return mat

    def up_matrix(self, L: int) -> np.ndarray:
        """W_up (n_ff, n_embd) float32(キャッシュしない)。ニューロン n の入力側の重みは [n, :](§6.16 gain)。"""
        self._internal("MLP のニューロンの重みを読む処理")
        name = f"blk.{L}.ffn_up.weight"
        if not self.has_tensor(name):
            raise ValueError(f"{name} がありません(MoE や gate と up が 1 つのテンソルの arch は gain に未対応)")
        mat = tensor_to_f32(self.tensor(name))
        expected = (self.meta.n_ff_at(L), self.meta.n_embd)
        if mat.shape != expected:
            raise ValueError(f"{name} の形状 {mat.shape} が期待値 {expected} と違います")
        return mat

    # MoE の層(CHANGE-05)では、下の読み口は層の中の通し番号 i = e·n_ff_exp + n で専門家 e のニューロン n を指す
    # (マップの専門家のタイルの並びと同じ)。押すと「書き込み方向の押し」(§C)

    def n_units(self, L: int) -> int:
        """層 L のニューロンの数(MoE の層は全専門家の合計)。"""
        if self.meta.n_expert and self.is_moe(L):
            li = self.arch.layers[L]
            return li.n_expert * li.n_ff
        return self.meta.n_ff_at(L)

    def moe_split(self, L: int, i: int) -> tuple[int, int]:
        """MoE の層の通し番号 → (専門家, ニューロン)。"""
        n_ff = self.arch.layers[L].n_ff
        return int(i) // n_ff, int(i) % n_ff

    def down_column(self, L: int, n: int) -> np.ndarray:
        if self.meta.n_expert and self.is_moe(L):
            e, k = self.moe_split(L, n)
            return self.expert_down(L, e)[:, k].copy()
        return self.down_matrix(L)[:, n].copy()

    def down_norms(self, L: int) -> np.ndarray:
        """‖W_down[:, n]‖ 全 n(MoE の層は通し番号の順)。"""
        if self.meta.n_expert and self.is_moe(L):
            return self.expert_down_norms(L).reshape(-1)
        L = self.stored(L)
        if L not in self._norms:
            self._norms[L] = np.linalg.norm(self.down_matrix(L), axis=0).astype(np.float32)
        return self._norms[L]

    def unit_matrix(self, L: int) -> np.ndarray:
        """W_down の列を単位ベクトルにしたもの (n_embd, n_ff)(MoE の層は全専門家を通し番号の順につないだもの)。"""
        if self.meta.n_expert and self.is_moe(L):
            li = self.arch.layers[L]
            nrm = self.expert_down_norms(L)
            return np.concatenate([self.expert_down(L, e) / _safe(nrm[e])[None, :] for e in range(li.n_expert)], axis=1)
        return self.down_matrix(L) / _safe(self.down_norms(L))[None, :]

    def unit_columns(self, L: int, idx) -> np.ndarray:
        """unit_matrix(L)[:, idx] を、要る専門家だけ dequantize して作る (n_embd, len(idx))。"""
        idx = np.asarray(idx, dtype=np.int64)
        if not (self.meta.n_expert and self.is_moe(L)):
            return self.unit_matrix(L)[:, idx]
        n_ff = self.arch.layers[L].n_ff
        out = np.empty((self.meta.n_embd, idx.size), np.float32)
        nrm = self.expert_down_norms(L)
        for e in np.unique(idx // n_ff):
            sel = np.flatnonzero(idx // n_ff == e)
            k = idx[sel] % n_ff
            out[:, sel] = self.expert_down(L, int(e))[:, k] / _safe(nrm[e][k])[None, :]
        return out

    # --- MoE の専門家(CHANGE-05) -------------------------------------------------------------------
    # 専門家のテンソルは numpy (n_expert, …) の 3D。専門家 1 つ分(data[e])だけを dequantize し、層全体は一度に展開しない

    def is_moe(self, L: int) -> bool:
        return self.arch.layers[L].ffn.startswith("moe")

    def moe_layer(self, L: int):
        """層 L の LayerInfo(MoE でなければ GneError)。"""
        from .steer import GneError
        if not 0 <= L < self.meta.n_layer:
            raise GneError("BAD_RECIPE", f"層 {L} は範囲外です")
        li = self.arch.layers[L]
        if not li.ffn.startswith("moe"):
            raise GneError("BAD_RECIPE", f"層 {L} は MoE ではありません({li.ffn})。ニューロンは L:N の形です")
        return li

    def _expert_slab(self, name: str, e: int) -> np.ndarray:
        self._internal("専門家の重みを読む処理")
        key = (name, e)
        cache = self.__dict__.setdefault("_exp_cache", OrderedDict())
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        t = self.tensor(name)
        if not 0 <= e < t.data.shape[0]:
            from .steer import GneError
            raise GneError("BAD_RECIPE", f"専門家 {e} は範囲外です(0..{t.data.shape[0] - 1})")
        slab = _slab_to_f32(t, e)
        cache[key] = slab
        while sum(x.nbytes for x in cache.values()) > EXPERT_CACHE_BYTES and len(cache) > 1:
            cache.popitem(last=False)
        return slab

    def expert_down(self, L: int, e: int) -> np.ndarray:
        """専門家 e の W_down (n_embd, n_ff_exp)。ニューロン n の書き込み方向は [:, n]。"""
        self.moe_layer(L)
        return self._expert_slab(f"blk.{L}.ffn_down_exps.weight", e)

    def expert_up(self, L: int, e: int) -> np.ndarray:
        """専門家 e の W_up (n_ff_exp, n_embd)。ニューロン n の入力側は [n, :](gain)。"""
        self.moe_layer(L)
        return self._expert_slab(f"blk.{L}.ffn_up_exps.weight", e)

    def expert_gate(self, L: int, e: int) -> np.ndarray:
        self.moe_layer(L)
        return self._expert_slab(f"blk.{L}.ffn_gate_exps.weight", e)

    def expert_down_norms(self, L: int) -> np.ndarray:
        """‖W_down_e[:, n]‖ (n_expert, n_ff_exp)。"""
        self._internal("専門家の重みを読む処理")
        li = self.moe_layer(L)
        key = ("exp", L)
        if key not in self._norms:
            t = self.tensor(f"blk.{L}.ffn_down_exps.weight")
            self._norms[key] = np.stack([np.linalg.norm(_slab_to_f32(t, e), axis=0) for e in range(li.n_expert)]).astype(np.float32)
        return self._norms[key]

    def router(self, L: int) -> np.ndarray:
        """ルーター W_r (n_expert, n_embd)。logit_e = W_r[e] · x。"""
        self._internal("専門家のルーターの重みを読む処理")
        self.moe_layer(L)
        return tensor_to_f32(self.tensor(f"blk.{L}.ffn_gate_inp.weight")).reshape(self.arch.layers[L].n_expert, -1)

    def router_bias_name(self, L: int) -> str | None:
        for nm in (f"blk.{L}.exp_probs_b.bias", f"blk.{L}.ffn_exp_probs_b.bias"):
            if nm in self._tensors:
                return nm
        return None

    def router_bias(self, L: int) -> np.ndarray | None:
        """ルーターのバイアス (n_expert,)(選択にだけ効く)。無い arch は None。"""
        self._internal("専門家のルーターの重みを読む処理")
        nm = self.router_bias_name(L)
        return None if nm is None else tensor_to_f32(self.tensor(nm)).reshape(-1)

    def shexp_down(self, L: int) -> np.ndarray:
        """shared expert の W_down (n_embd, n_ff_shexp)。"""
        self._internal("専門家の重みを読む処理")
        from .steer import GneError
        name = f"blk.{self.stored(L)}.ffn_down_shexp.weight"
        if not self.has_tensor(name):
            raise GneError("BAD_RECIPE", f"層 {L} に shared expert はありません")
        return tensor_to_f32(self.tensor(name))

    def latent_up_name(self, L: int) -> str | None:
        """MoE latent bottleneck 出口のテンソル名 (nemochonk: ffn_latent_up / hy_v4_flash: ffn_routed_up)。"""
        st_L = self.stored(L)
        for base in ("ffn_latent_up", "ffn_routed_up"):
            name = f"blk.{st_L}.{base}.weight"
            if self.has_tensor(name):
                return name
        return None

    def latent_up(self, L: int) -> np.ndarray:
        """MoE latent bottleneck 出口の W_latent_up (n_embd, n_latent)(nemochonk / hy_v4_flash)。"""
        self._internal("専門家の重みを読む処理")
        from .steer import GneError
        name = self.latent_up_name(L)
        if name is None:
            raise GneError("BAD_RECIPE", f"層 {L} に ffn_latent_up / ffn_routed_up はありません")
        return tensor_to_f32(self.tensor(name))

    def shexp_up(self, L: int) -> np.ndarray:
        self._internal("専門家の重みを読む処理")
        from .steer import GneError
        name = f"blk.{L}.ffn_up_shexp.weight"
        if not self.has_tensor(name):
            raise GneError("BAD_RECIPE", f"層 {L} に shared expert の ffn_up はありません")
        return tensor_to_f32(self.tensor(name))

    # --- attention ヘッド(CHANGE-04) -------------------------------------------------------------

    @property
    def arch(self):
        """arch.ArchInfo(層ごとの mixer・ヘッドの数と幅)。"""
        if getattr(self, "_arch", None) is None:
            from .arch import arch_info
            self._arch = arch_info(self)
        return self._arch

    def head_block(self, L: int, h: int) -> tuple[str, int, int]:
        """ヘッド h が残差に書き込む重み行列の名前と列ブロック [lo, hi)。W_O(numpy (n_embd, n_head·head_dim))の列 lo:hi が
        ヘッド h の出力を残差に書く(ggml ne = [n_head·head_dim, n_embd] の ne0 方向)。"""
        self._internal("ヘッドの重みを読む処理")
        from .steer import GneError
        if not 0 <= L < self.meta.n_layer:
            raise GneError("BAD_RECIPE", f"層 {L} は範囲外です")
        li = self.arch.layers[L]
        if li.head_writer is None or not li.head_dim:
            raise GneError("ARCH_UNSUPPORTED", f"層 {L}({li.mixer})にはヘッドが残差に書き込む重み行列がありません")
        if not 0 <= h < li.n_head:
            raise GneError("BAD_RECIPE", f"L{L} のヘッド {h} は範囲外です(0..{li.n_head - 1})")
        return f"blk.{L}.{li.head_writer}.weight", h * li.head_dim, (h + 1) * li.head_dim

    def head_writer_matrix(self, L: int) -> np.ndarray:
        """層 L の W_O(または ssm_out)(n_embd, n_head·head_dim) float32(キャッシュしない)。"""
        name, _, _ = self.head_block(L, 0)
        mat = tensor_to_f32(self.tensor(name))
        li = self.arch.layers[L]
        if mat.shape != (self.meta.n_embd, li.n_head * li.head_dim):
            raise ValueError(f"{name} の形状 {mat.shape} が期待値 {(self.meta.n_embd, li.n_head * li.head_dim)} と違います")
        return mat

    def head_write_matrix(self, L: int, h: int) -> np.ndarray:
        """ヘッド h の書き込み (n_embd, head_dim)。"""
        _, lo, hi = self.head_block(L, h)
        return np.ascontiguousarray(self.head_writer_matrix(L)[:, lo:hi])

    # --- 出力側(logit lens) --------------------------------------------------------------------

    def output_norm_weight(self) -> np.ndarray:
        """最終 RMSNorm の γ。Qwen3-Next/3.5・Gemma の「1 + w」は変換時に畳み込まれている(conversion/qwen.py, gemma.py)。"""
        self._internal("出力層で残差を読む処理(logit lens など)")
        if not self.has_tensor("output_norm.weight") and self.has_tensor("output_hc_norm.weight"):
            # 残差が複数本の arch(qwen4exp)は最後の混ぜ合わせが norm を兼ねる。流れごとの係数の平均で近似する(ゲートは入力に依るので入らない)
            hc = int(self.field(f"{self.meta.arch}.hyper_connection.count"))
            g = np.asarray(tensor_to_f32(self.tensor("output_hc_norm.weight")), dtype=np.float32).reshape(hc, -1)
            return g.mean(axis=0)
        return np.asarray(tensor_to_f32(self.tensor("output_norm.weight")), dtype=np.float32).reshape(-1)

    def output_tensor_name(self) -> str:
        return "token_embd.weight" if self.meta.tied_output else "output.weight"

    def output_rows(self, chunk: int = 8192):
        """W_U (n_vocab, n_embd) を行チャンクごとに float32 で返す: (開始行, (rows, n_embd))。"""
        self._internal("出力層で残差を読む処理(logit lens など)")
        t = self.tensor(self.output_tensor_name())
        data = t.data
        n = data.shape[0]
        for i in range(0, n, chunk):
            part = data[i:i + chunk]
            if t.tensor_type == GGMLQuantizationType.F32:
                rows = np.asarray(part, dtype=np.float32)
            elif t.tensor_type == GGMLQuantizationType.F16:
                rows = np.asarray(part).astype(np.float32)
            elif dequantizable(t.tensor_type):
                rows = dequantize(np.asarray(part), t.tensor_type)
            else:
                raise NotImplementedError(f"{t.name}: 量子化型 {t.tensor_type.name} は dequantize できません")
            if getattr(t, "hdmd", None) is not None:          # prism.hadamard: 出力層も入力の軸で回してある
                rows = t.hdmd.to_true(t.name, rows)
            yield i, rows

    def embed_rows(self, ids) -> np.ndarray:
        """token_embd の指定の行だけを float32 で(全語彙を dequantize しない)。埋め込みに倍率を掛ける arch(Gemma)は未考慮。"""
        self._internal("埋め込みの重みを読む処理")
        t = self.tensor("token_embd.weight")
        rows = np.asarray(t.data)[np.asarray(ids, dtype=np.int64)]
        if t.tensor_type == GGMLQuantizationType.F32:
            out = rows.astype(np.float32)
        elif t.tensor_type == GGMLQuantizationType.F16:
            out = rows.view(np.float16).astype(np.float32) if rows.dtype != np.float16 else rows.astype(np.float32)
        else:
            out = dequantize(rows, t.tensor_type)
        if self.hadamard is not None and "token_embd.weight" in self.hadamard.inverse:   # 回した行(latent)を元の向きに
            out = self.hadamard.embed_true(out)
        return out

    def unit_direction(self, L: int, n: int) -> np.ndarray:
        col = self.down_column(L, n)
        return col / np.linalg.norm(col)
