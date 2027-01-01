"""方向の射影消去(directional ablation、本体設計 §6.17、`gne ablate`)。

残差に書き込む行列 W(出力 = W x、numpy 形状 (n_embd, in))について W' = (I − s·r rᵀ) W = W − s·r (rᵀ W)。
s = 1 で W の出力から r 成分が常に消える(s < 1 は部分消去)。入力に依らないので rank-1 LoRA で表せる(§6.16 の gain と同じ構図):

    A = rᵀ W (1 × in)、B = −s·r (n_embd × 1)  →  W x + B (A x) = W x − s·r (r · W x)

対象(残差ライター)は configs/arch/residual_writers.yaml。層ごとに attn_output / ssm_out / ffn_down(MoE は
ffn_down_exps の軸 1 と ffn_down_shexp)のうち GGUF にあるもの。

埋め込み(token_embd、行ごとに e − s(e·r) r):
- bake は書き換える(--skip-embed で省く)。
- LoRA でも表せる: llama.cpp の build_inp_embd は token_embd の LoRA を get_rows の後に足す
  (lora_a = E r の (n_vocab, 1)、lora_b = −s·r の (n_embd, 1)。向きが他のテンソルと逆)。ただし出力層を埋め込みと
  共有するモデル(tied)では、出力層のテンソルも token_embd.weight という名前で、通常の向きの LoRA として掛けられて
  形が合わない。tied のモデルの LoRA には埋め込みを入れない(埋め込みの r 成分が残る。V13 は「埋め込みの r 成分のまま」を見る)。
MoE の LoRA(ffn_down_exps)は未対応(bake だけ)。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml
from gguf import GGMLQuantizationType, GGUFValueType, GGUFWriter
from gguf import quants as gquants

from .steer import GneError, copy_gguf_header
from .store import CONFIGS
from .weights import tensor_to_f32

Progress = Callable[[int, int, str], None]
# llama-quantize がこの型への量子化に imatrix を要求する(src/llama-quant.cpp tensor_requires_imatrix。埋め込みは除く)
_NEEDS_IMATRIX = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"}


def writers_table(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or CONFIGS / "arch" / "residual_writers.yaml").read_text(encoding="utf-8"))


def residual_writers(weights) -> dict[int, list[str]]:
    """層 → ライターのテンソル名(GGUF にあるものだけ)。MTP(nextn)の層は除く: 推論の本流では実行されず、
    MTP を使わない読み込みではテンソルが作られないので、LoRA に含めると読み込みが拒否される。"""
    cands = writers_table()["candidates"]
    out = {}
    for L in range(weights.meta.n_layer):
        if weights.has_tensor(f"blk.{L}.nextn.eh_proj.weight"):
            continue
        names = [f"blk.{L}.{c}.weight" for c in cands if weights.has_tensor(f"blk.{L}.{c}.weight")]
        if names:
            out[L] = names
    return out


def embed_in_lora(weights) -> bool:
    """LoRA に埋め込みを入れられるか(出力層が別にあるモデルだけ)。"""
    return not weights.meta.tied_output and weights.has_tensor("token_embd.weight")


def writer_info(weights) -> dict:
    """gne info 用: arch を確かめたか、post-norm か、ライターの種類ごとの数、LoRA では消せないバイアス。"""
    m, t = weights.meta, writers_table()
    ws = residual_writers(weights)
    counts: dict[str, int] = {}
    for names in ws.values():
        for n in names:
            kind = n.split(".", 2)[2].removesuffix(".weight")
            counts[kind] = counts.get(kind, 0) + 1
    biases = sorted(n.replace(".weight", ".bias") for names in ws.values() for n in names
                    if weights.has_tensor(n.replace(".weight", ".bias")))
    warn = []
    if m.n_expert:
        warn.append("MoE の ffn_down_exps は bake でだけ射影できます(LoRA は未対応)")
    pn = any(li.post_norm_mixer or li.post_norm_ffn for li in weights.arch.layers)
    if m.arch in t.get("post_norm", []) or pn:
        warn.append(f"{m.arch} は書き込み行列の出力を正規化してから残差に足すので、射影消去は実行しますが、方向 r の成分は完全には"
                    "消えません(LFM3-1.7B・Gemma 3 1B で測った値: 層全体の書き込みから r を引いても、残差に入る値には r の成分が"
                    "中央値で 1〜5 割残る)")
    if m.arch not in t.get("verified", []):
        warn.append(f"{m.arch} の残差ライターはグラフを読んで確かめていません(テンソル名で推定)")
    if biases:
        warn.append(f"ライターのバイアス {len(biases)} 個は LoRA では射影できません(bake では射影する)")
    if not embed_in_lora(weights):
        warn.append("出力層が埋め込みと共有(tied)なので、LoRA では埋め込みの r 成分が残ります(bake なら消せる)")
    return {"verified": m.arch in t.get("verified", []), "post_norm": bool(m.arch in t.get("post_norm", []) or pn),
            "counts": counts, "n_layers": len(ws), "biases": biases[:8], "embed_in_lora": embed_in_lora(weights),
            "warnings": warn, "checked_llama_cpp": t.get("checked_llama_cpp")}


def unit(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(r))
    if n == 0:
        raise GneError("BAD_DIRECTION", "方向の長さが 0 です")
    return (r / n).astype(np.float32)


def vector_key(r: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(unit(r)).tobytes()).hexdigest()[:12]


def _select_layers(weights, layers) -> list[int]:
    ws = residual_writers(weights)
    return sorted(ws) if layers is None else [L for L in layers if L in ws]


def layer_list(spec: str | list[int] | None) -> list[int] | None:
    """"all" / None → None(全層)、"10-40"・"10-40:2"・"1,5,9-12" → 層の一覧。"""
    if spec is None or spec == "all":
        return None
    if isinstance(spec, list):
        return sorted({int(x) for x in spec})
    import re
    out = set()
    for part in str(spec).split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*(?::\s*(\d+))?)?\s*", part)
        if not m:
            raise GneError("BAD_ARGS", f"層の指定 {spec!r} を読めません(例 all、10-40、10-40:2、1,5,9-12)")
        a, b, st = m.groups()
        out |= set(range(int(a), int(b) + 1, int(st or 1))) if b else {int(a)}
    return sorted(out)


def per_layer_directions(raw: dict[int, np.ndarray], Ls: list[int], name: str = "") -> dict[int, np.ndarray]:
    """層ごとの方向(--per-layer)。方向の無い層(最終層など)は、それより前で一番近い層の方向を使う。長さが 0 の層(短い畳み込みの
    最初の層など)があれば、理由と使える層を添えて止める(v0.9.0)。"""
    from .direction import zero_length_error
    have = sorted(raw)
    out = {}
    for L in Ls:
        src = L if L in raw else max([x for x in have if x <= L], default=have[0])
        if not np.any(np.asarray(raw[src])):
            e = zero_length_error(name or "(層ごと)", raw, src, "層ごとの方向の消去(--per-layer)")
            e.hint = (e.hint or "") + "(--layers で、その層から始めてください)"
            raise e
        out[L] = unit(raw[src])
    return out


# --- LoRA ---------------------------------------------------------------------------------------------

def projection_rows(weights, R: np.ndarray, *, layers: list[int] | None = None,
                    progress: Progress | None = None) -> dict[str, np.ndarray]:
    """ライターごとに R @ W((k, in))。R は (k, n_embd) の単位ベクトルの行。k 本の方向をまとめて 1 回で計算する
    (ライターを 1 つずつ dequantize するので、層選びで候補が多くても重みを読むのは 1 回)。"""
    m = weights.meta
    if m.n_expert:
        raise GneError("ARCH_UNSUPPORTED", "MoE の射影消去は LoRA では未対応です(gne ablate --bake を使ってください)",
                       "attention の書き込みだけなら gne headproj ablate --direction <方向> で LoRA にできます")
    R = np.atleast_2d(np.asarray(R, dtype=np.float32))
    if R.shape[1] != m.n_embd:
        raise GneError("BAD_DIRECTION", f"方向の長さ {R.shape[1]} が n_embd={m.n_embd} と違います")
    ws = residual_writers(weights)
    Ls = [L for L in _select_layers(weights, layers)]
    out: dict[str, np.ndarray] = {}
    for i, L in enumerate(Ls):
        for name in ws[L]:
            W = tensor_to_f32(weights.tensor(name))
            if W.ndim != 2 or W.shape[0] != m.n_embd:
                raise GneError("ARCH_UNSUPPORTED", f"{name} の形状 {W.shape} は (n_embd, in) ではありません")
            out[name] = R @ W
        if progress:
            progress(i + 1, len(Ls), "ablate: rᵀW")
    return out


def embed_projection(weights, R: np.ndarray, *, chunk: int = 16384) -> np.ndarray:
    """E @ Rᵀ((n_vocab, k))。埋め込みを chunk 行ずつ dequantize する。"""
    t = weights.tensor("token_embd.weight")
    R = np.atleast_2d(np.asarray(R, dtype=np.float32))
    n_vocab = int(np.asarray(t.data).shape[0])
    out = np.empty((n_vocab, R.shape[0]), dtype=np.float32)
    for c0 in range(0, n_vocab, chunk):
        out[c0:c0 + chunk] = weights.embed_rows(np.arange(c0, min(c0 + chunk, n_vocab))) @ R.T
    return out


def write_lora_tensors(weights, tensors: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path, *, name: str,
                       kv: dict[str, str] | None = None, dtype=np.float32, source_id: bool = True) -> dict:
    """LoRA アダプタ GGUF を書く(ablate・ヘッドの方向成分の射影 CHANGE-06・因果スクリーニングで共用)。
    tensors[テンソル名] = (lora_a, lora_b)。ふつうのテンソルは lora_a (r, in)・lora_b (n_embd, r)(numpy の形。
    W x + B (A x))、token_embd は lora_a (n_vocab, r)・lora_b (n_embd, r)(get_rows の後に足す向き)。
    adapter.lora.alpha は書かない(倍率 = アダプタの倍率。層ごとに r が違っても 1 倍)。dtype=np.float16 で半分の大きさ
    (スクリーニングの一時ファイル用)。kv は gne.* のメタデータ(JSON の文字列)。source_id=False なら、元のモデルの識別子
    (gne.source_model_id)を書かない(人に渡す版。name にも元のモデルの名前を入れないのは呼ぶ側の役目)。
    general.architecture(arch の名前)は、llama.cpp がアダプタとモデルの組み合わせを確かめるのに使うので、いつも書く。"""
    from .loop import to_stored
    tensors = to_stored(weights, tensors)        # 同じ層を 2 回実行する arch: 2 回目の層の名前を、重みを持つ層の名前に
    m = weights.meta
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), arch=m.arch)
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_name(name)
    for k, v in (kv or {}).items():
        w.add_key_value(k, v, GGUFValueType.STRING)
    if source_id:
        w.add_key_value("gne.source_model_id", m.model_id, GGUFValueType.STRING)
    if getattr(weights, "loop", None) is not None and getattr(weights, "per_visit_names", False):
        from .loop import LORA_KEY                # 1 回目と 2 回目に別々に当てる形。修正なしの llama.cpp では読まない
        w.add_key_value(LORA_KEY, "per_visit", GGUFValueType.STRING)

    def order(n: str):
        parts = n.split(".")
        return (int(parts[1]) if parts[0] == "blk" else -1, n)
    for tname in sorted(tensors, key=order):
        A, B = tensors[tname]
        stored_a = np.ascontiguousarray(A, dtype=dtype)
        stored_b = np.ascontiguousarray(B, dtype=dtype)
        if (stored_a.ndim == stored_b.ndim == 2 and stored_a.shape[0] == stored_b.shape[1]
                and not tname.startswith("token_embd.")):
            dead = np.flatnonzero(~np.any(stored_a, axis=1) | ~np.any(stored_b, axis=0))
            if dead.size:
                import warnings
                warnings.warn(f"{tname}: LoRA のゼロランク {dead.tolist()}", RuntimeWarning, stacklevel=2)
        w.add_tensor(f"{tname}.lora_a", stored_a)
        w.add_tensor(f"{tname}.lora_b", stored_b)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {"path": str(path), "n_tensors": len(tensors), "bytes": Path(path).stat().st_size,
            "rank": {n: int(np.asarray(B).shape[-1]) for n, (_, B) in tensors.items()}}   # 専門家の 3 次元 (E, out, r) も最後の軸


def _twin_projections(weights, rs: dict[str, np.ndarray], rows: dict[str, np.ndarray], scale: float):
    """同じ層を 2 回実行するモデルで 2 回の重みが共有されているとき、1 回目と 2 回目のテンソル名で別々の方向を消す射影
    (--per-layer)を、2 つの射影を続けて掛けた 1 つの LoRA にする: W' = (I − s r₂r₂ᵀ)(I − s r₁r₁ᵀ) W
    = W − s r₁(r₁ᵀW) − s r₂(r₂ᵀW − s (r₂·r₁) r₁ᵀW)。→ (残りの rs, 残りの rows, 合成したテンソル)。"""
    plan = getattr(weights, "loop", None)
    if plan is None or getattr(weights, "per_visit_names", False):
        return rs, rows, {}
    rs, rows = dict(rs), dict(rows)
    out = {}
    for name in [n for n in rows if plan.stored_name(n) != n]:
        first = plan.stored_name(name)
        if first not in rows:
            rows[first], rs[first] = rows.pop(name), rs.pop(name)
            continue
        r1, r2 = np.asarray(rs.pop(first), np.float64), np.asarray(rs.pop(name), np.float64)
        a1, a2 = np.asarray(rows.pop(first), np.float64), np.asarray(rows.pop(name), np.float64)
        if np.array_equal(r1, r2):                     # 同じ方向なら 1 回(射影は 2 回掛けても同じ)
            rows[first], rs[first] = a1, r1
            continue
        A = np.stack([a1, a2 - scale * float(r2 @ r1) * a1]).astype(np.float32)
        B = np.stack([-scale * r1, -scale * r2], axis=1).astype(np.float32)
        out[first] = (A, B)
    return rs, rows, out


def write_ablation_lora(weights, rs: dict[str, np.ndarray], rows: dict[str, np.ndarray], path: str | Path, *,
                        meta: dict | None = None, scale: float = 1.0, embed: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """rows[テンソル名] = rᵀW(in,)、rs[テンソル名] = そのテンソルで消す単位ベクトル r を LoRA GGUF に書く。
    embed = (E r (n_vocab,), r) なら token_embd の LoRA も入れる(tied でないモデルだけ)。"""
    m = weights.meta
    rs, rows, twin = _twin_projections(weights, rs, rows, scale)
    tensors: dict[str, tuple[np.ndarray, np.ndarray]] = dict(twin)
    if embed is not None:
        if not embed_in_lora(weights):
            raise GneError("BAD_ARGS", "出力層が埋め込みと共有(tied)のモデルでは、LoRA に埋め込みを入れられません")
        ea, er = embed
        tensors["token_embd.weight"] = (np.asarray(ea, dtype=np.float32).reshape(-1, 1),
                                        (-scale * np.asarray(er, dtype=np.float32)).reshape(-1, 1))
    for name in rows:
        tensors[name] = (np.asarray(rows[name], dtype=np.float32).reshape(1, -1),
                         (-scale * np.asarray(rs[name], dtype=np.float32)).reshape(-1, 1))
    rep = write_lora_tensors(weights, tensors, path,
                             name=f"{m.name} ablate" + (f" {meta['direction']}" if meta and meta.get("direction") else ""),
                             kv={"gne.ablate": json.dumps({**(meta or {}), "scale": scale, "embed": embed is not None},
                                                          ensure_ascii=False)})
    return {"path": rep["path"], "n_tensors": rep["n_tensors"], "embed": embed is not None, "bytes": rep["bytes"]}


def writer_dirs(weights, names_by_layer: dict[int, list[str]], per: dict[int, np.ndarray], correction: bool) -> dict[str, np.ndarray]:
    """書き込み行列(とバイアス)の名前 → そのテンソルから引く単位ベクトル。出力のあとに正規化がある層を補正するなら
    normalize(γ⊙r̂)(混ぜる層の書き込み行列は注意の後の γ、ffn_down 系は MLP の後の γ。v0.9.0)、それ以外は r̂。"""
    from .postnorm import corrected_dir, writer_side
    return {n: corrected_dir(weights, L, per[L], writer_side(n), correction=correction)
            for L, names in names_by_layer.items() for n in names}


def ablation_side_warning(weights, Ls: list[int], per: dict[int, np.ndarray], correction: bool) -> str | None:
    """補正つきで消すとき、残差が r̂ 以外へも大きく動く層の警告(postnorm.side_warning)。"""
    if not correction:
        return None
    from .postnorm import side_warning
    return side_warning(weights, [(L, s, per[L]) for L in Ls for s in ("mixer", "ffn")])


def export_ablation_lora(weights, r: np.ndarray | dict[int, np.ndarray], path: str | Path, *,
                         layers: list[int] | None = None, scale: float = 1.0, embed: bool = True,
                         meta: dict | None = None, progress: Progress | None = None, correction: bool = True) -> dict:
    """方向 r(1 本を全層に。dict なら層ごとの r_L を各層のライターに = --per-layer)を消す LoRA を書く。
    embed は tied でないモデルで埋め込みも入れるか(層ごとの方向のときは入れない)。correction: 出力のあとに正規化がある層では
    書き込みから normalize(γ⊙r̂) を引く(残差の r̂ の成分がちょうど消える。v0.9.0。False なら v0.8.x と同じ r̂)。"""
    m = weights.meta
    if m.n_expert:
        raise GneError("ARCH_UNSUPPORTED", "MoE の射影消去は LoRA では未対応です(gne ablate --bake を使ってください)",
                       "attention の書き込みだけなら gne headproj ablate --direction <方向> で LoRA にできます")
    Ls = _select_layers(weights, layers)
    warnings = []
    per = per_layer_directions(r, Ls, (meta or {}).get("direction") or "") if isinstance(r, dict) else {L: unit(r) for L in Ls}
    ws = residual_writers(weights)
    dirs = writer_dirs(weights, {L: ws[L] for L in Ls}, per, correction)
    rows = {}
    for i, L in enumerate(Ls):
        for name in ws[L]:
            W = tensor_to_f32(weights.tensor(name))
            if W.ndim != 2 or W.shape[0] != m.n_embd:
                raise GneError("ARCH_UNSUPPORTED", f"{name} の形状 {W.shape} は (n_embd, in) ではありません")
            rows[name] = dirs[name] @ W
        if progress:
            progress(i + 1, len(Ls), "ablate: rᵀW")
    emb = None
    if isinstance(r, dict):
        if embed:
            warnings.append("層ごとの方向(--per-layer)では埋め込みは射影しません")
    else:
        ru = unit(r)
        if embed and embed_in_lora(weights):
            emb = (embed_projection(weights, ru[None, :])[:, 0], ru)
        elif embed:
            warnings.append("出力層が埋め込みと共有(tied)なので、LoRA には埋め込みを入れていません(r 成分が埋め込みの分だけ残る)")
    sw = ablation_side_warning(weights, Ls, per, correction)
    if sw:
        warnings.append(sw)
    rep = write_ablation_lora(weights, dirs, rows, path,
                              meta={**(meta or {}), "layers": Ls, "proj_correction": "postnorm" if correction else "none"},
                              scale=scale, embed=emb)
    return {**rep, "layers": Ls, "scale": scale, "warnings": warnings, "proj_correction": "postnorm" if correction else "none"}


# --- bake -------------------------------------------------------------------------------------------------

def _project(W: np.ndarray, r: np.ndarray, s: float, axis: int) -> np.ndarray:
    """W の軸 axis(長さ n_embd)から r 成分を s だけ取り除く。2D の軸 0(ライター)、軸 1(埋め込み)、3D の軸 1(MoE)。"""
    W = np.array(W, dtype=np.float32, copy=True)          # F32 のテンソルは読み取り専用の memmap
    if W.ndim == 2 and axis == 0:
        W -= s * np.outer(r, r @ W)
    elif W.ndim == 2 and axis == 1:
        W -= s * np.outer(W @ r, r)
    elif W.ndim == 3 and axis == 1:
        W -= s * np.einsum("i,ej->eij", r, np.einsum("i,eij->ej", r, W))
    else:
        raise GneError("ARCH_UNSUPPORTED", f"形状 {W.shape} の軸 {axis} は射影できません")
    return W


def _encode(W: np.ndarray, requant: str):
    if requant == "f16":
        return W.astype(np.float16), GGMLQuantizationType.F16
    if requant == "q8_0":
        return gquants.quantize(W, GGMLQuantizationType.Q8_0), GGMLQuantizationType.Q8_0
    raise GneError("BAD_ARGS", "--requant は q8_0 か f16 です")


def _moe_writers(weights, Ls: list[int]) -> dict[str, int]:
    """MoE のライター(射影の軸)。ffn_down_exps は (n_expert, n_embd, n_ff) の軸 1、ffn_down_shexp は軸 0。"""
    out = {}
    for L in Ls:
        for nm, ax in (("ffn_down_exps", 1), ("ffn_down_shexp", 0)):
            if weights.has_tensor(f"blk.{L}.{nm}.weight"):
                out[f"blk.{L}.{nm}.weight"] = ax
    return out


def bake_ablation_gguf(weights, r: np.ndarray | dict[int, np.ndarray], dst: str | Path, *, layers: list[int] | None = None,
                       scale: float = 1.0, embed: bool = True, requant: str = "q8_0", meta: dict | None = None,
                       progress: Progress | None = None, correction: bool = True) -> dict:
    """ライター(と埋め込み)から r を射影した GGUF を書く。書き換えたテンソルだけ Q8_0 か F16 にし、他は生バイトのまま写す。
    大きなモデルでもメモリに載せるのは 1 テンソルずつ(書く直前に dequantize → 射影 → 量子化)。"""
    if Path(weights.path).resolve() == Path(dst).resolve():
        raise GneError("BAD_ARGS", "--in と --out が同じファイルです")
    _encode(np.zeros((1, 32), np.float32), requant)                  # 型の誤りを先に返す
    Ls = _select_layers(weights, layers)
    ws = residual_writers(weights)
    per = per_layer_directions(r, Ls, (meta or {}).get("direction") or "") if isinstance(r, dict) else {L: unit(r) for L in Ls}
    axes = {n: 0 for L in Ls for n in ws[L] if not n.endswith("ffn_down_exps.weight")}
    axes.update(_moe_writers(weights, Ls))
    biases = {n.replace(".weight", ".bias"): n for n in axes if weights.has_tensor(n.replace(".weight", ".bias"))}
    by_layer: dict[int, list[str]] = {}
    for n in list(axes) + list(biases):
        by_layer.setdefault(int(n.split(".")[1]), []).append(n)
    dirs = writer_dirs(weights, by_layer, per, correction)          # 名前ごとの引く向き(補正つきなら normalize(γ⊙r̂))
    emb_r = None
    if embed:
        emb_r = per[Ls[0]] if isinstance(r, dict) else unit(r)        # 層ごとのときは最初の層の方向
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    w = copy_gguf_header(weights, dst, tag=" +ablate" + (f":{meta['direction']}" if meta and meta.get("direction") else ""),
                         recipe=None)
    w.add_key_value("gne.ablate", json.dumps({**(meta or {}), "layers": Ls, "scale": scale, "embed": embed,
                                              "requant": requant, "proj_correction": "postnorm" if correction else "none"},
                                             ensure_ascii=False), GGUFValueType.STRING)

    def layer_of(name: str) -> int:
        return int(name.split(".")[1])
    todo = []
    for t in weights.reader.tensors:
        if t.name in axes:
            todo.append((t, "writer"))
        elif t.name in biases:
            todo.append((t, "bias"))
        elif embed and t.name == "token_embd.weight":
            todo.append((t, "embed"))
        else:
            todo.append((t, None))
    # テンソル情報を先に書く(形とバイト数は量子化の規則から決まる)
    modified = []
    for t, kind in todo:
        if kind is None:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, raw_dtype=t.tensor_type)
            continue
        shape = tuple(int(x) for x in reversed(t.shape))                # ne の逆順 = numpy の論理形状
        if kind == "bias":
            qt, dt, nb = GGMLQuantizationType.F32, np.float32, int(np.prod(shape)) * 4
            w.add_tensor_info(t.name, shape, dt, nb, raw_dtype=qt)
        elif requant == "f16":
            w.add_tensor_info(t.name, shape, np.float16, int(np.prod(shape)) * 2, raw_dtype=GGMLQuantizationType.F16)
        else:
            bshape = gquants.quant_shape_to_byte_shape(shape, GGMLQuantizationType.Q8_0)
            w.add_tensor_info(t.name, bshape, np.uint8, int(np.prod(bshape)), raw_dtype=GGMLQuantizationType.Q8_0)
        modified.append({"tensor": t.name, "from": t.tensor_type.name,
                         "to": "F32" if kind == "bias" else requant.upper(), "kind": kind})
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    done = 0
    for t, kind in todo:
        if kind is None:
            data = t.data
        elif kind == "writer":
            data, _ = _encode(_project(tensor_to_f32(t), dirs[t.name], scale, axes[t.name]), requant)
        elif kind == "bias":
            b = np.array(tensor_to_f32(t), dtype=np.float32).reshape(-1)
            rr = dirs[t.name]
            data = (b - scale * (b @ rr) * rr).astype(np.float32)
        else:
            data = _bake_embed(weights, t, emb_r, scale, requant)
        w.write_tensor_data(data, tensor_endianess=weights.reader.endianess)
        if kind is not None:
            done += 1
            if progress:
                progress(done, len(modified), "ablate: bake")
    w.close()
    sw = ablation_side_warning(weights, Ls, per, correction)
    return {"path": str(dst), "modified": modified, "n_modified": len(modified), "layers": Ls, "scale": scale,
            "embed": embed, "requant": requant, "bytes": Path(dst).stat().st_size,
            "proj_correction": "postnorm" if correction else "none",
            "warnings": (["出力層が埋め込みと共有(tied)なので、埋め込みの射影は出力層にも効きます"]
                         if embed and weights.meta.tied_output else []) + ([sw] if sw else [])}


def _bake_embed(weights, t, r: np.ndarray, s: float, requant: str, chunk: int = 16384) -> np.ndarray:
    n_vocab = int(np.asarray(t.data).shape[0])
    parts = []
    for c0 in range(0, n_vocab, chunk):
        E = weights.embed_rows(np.arange(c0, min(c0 + chunk, n_vocab)))
        parts.append(_encode(_project(E, r, s, 1), requant)[0])
    return np.concatenate(parts, axis=0)


# --- --via-f16(F16 で書いて llama-quantize で元の型に戻す)------------------------------------------------

def local_path_keys(path: str | Path) -> list[str]:
    """GGUF のメタデータのうち、手元のパスらしい文字列(ホームのフォルダ・/home/・/tmp/・C:\\Users\\)を含むキー。
    人に渡すファイルを作ったあとに確かめる(llama-quantize が imatrix を作った文章のパスを書くことがある)。"""
    import os

    from gguf import GGUFReader, GGUFValueType
    home = os.path.expanduser("~")
    marks = [m for m in (home, "/home/", "/Users/", "/tmp/", "\\Users\\") if m and m != "/"]
    out = []
    for f in GGUFReader(str(path)).fields.values():
        if f.name.startswith("tokenizer."):        # 語彙(何万もの文字列)は見ない
            continue
        if f.types and f.types[0] in (GGUFValueType.STRING, GGUFValueType.ARRAY):
            try:
                v = f.contents()
            except Exception:  # noqa: BLE001
                continue
            text = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
            if any(m in text for m in marks):
                out.append(f.name)
    return out


def find_imatrix(model_path: str | Path) -> Path | None:
    """モデルの隣の imatrix: <モデル名>.imatrix.gguf / .imatrix.dat / -imatrix.gguf / -imatrix.dat、無ければ imatrix.gguf /
    imatrix.dat(同じフォルダ)。「元の量子化の型に戻す」で imatrix を渡さなかったときに使う。"""
    p = Path(model_path)
    stem = p.name[:-len(".gguf")] if p.name.endswith(".gguf") else p.stem
    for name in (f"{stem}.imatrix.gguf", f"{stem}.imatrix.dat", f"{stem}-imatrix.gguf", f"{stem}-imatrix.dat",
                 "imatrix.gguf", "imatrix.dat"):
        c = p.with_name(name)
        if c.is_file():
            return c
    return None


def find_llama_quantize(path: str | None = None) -> str | None:
    if path:
        return path if Path(path).exists() else None
    env = os.environ.get("GNE_LLAMA_QUANTIZE")
    if env and Path(env).exists():
        return env
    here = Path(__file__).resolve().parent.parent / "build" / "llama.cpp" / "build" / "bin" / "llama-quantize"
    if here.exists():
        return str(here)
    return shutil.which("llama-quantize")


def tensor_types_file(weights, path: Path) -> None:
    """llama-quantize の --tensor-type-file: 全テンソルを元の型に(同じ型は写すだけ、F16 にした分は元の型へ量子化)。"""
    lines = []
    for t in weights.reader.tensors:
        if not t.name.endswith(".weight"):
            continue
        pat = "^" + t.name.replace(".", "\\.") + "$"
        lines.append(f"{pat}={t.tensor_type.name.lower()}")
    path.write_text("\n".join(lines) + "\n")


def bake_via_f16(weights, r, dst: str | Path, *, layers=None, scale: float = 1.0, embed: bool = True, meta: dict | None = None,
                 llama_quantize: str | None = None, imatrix: str | None = None, keep_f16: bool = False,
                 progress: Progress | None = None, correction: bool = True) -> dict:
    """書き換えるテンソルを F16 で書いた中間の GGUF を作り、llama-quantize で元の量子化型に戻す。"""
    return requant_via_f16(weights, lambda mid: bake_ablation_gguf(weights, r, mid, layers=layers, scale=scale, embed=embed,
                                                                   requant="f16", meta=meta, progress=progress,
                                                                   correction=correction),
                           dst, llama_quantize=llama_quantize, imatrix=imatrix, keep_f16=keep_f16)


def requant_via_f16(weights, write_mid: Callable[[Path], dict], dst: str | Path, *, llama_quantize: str | None = None,
                    imatrix: str | None = None, keep_f16: bool = False, neutral_imatrix: bool = False) -> dict:
    """write_mid(中間のパス) で書き換えたテンソルだけ F16 の GGUF を書かせ、llama-quantize で全テンソルを元の型に戻す
    (ablate と、ヘッドの方向成分の焼き込み CHANGE-06 で共用)。neutral_imatrix なら、llama-quantize がメタデータに書く
    imatrix のパス(quantize.imatrix.file)が手元のパスにならないよう、作業用のフォルダに「imatrix」の名前で置いて渡す。"""
    lq = find_llama_quantize(llama_quantize)
    if lq is None:
        raise GneError("TOOL_NOT_FOUND", "llama-quantize が見つかりません",
                       "--llama-quantize でパスを渡すか、環境変数 GNE_LLAMA_QUANTIZE を設定してください")
    # llama-quantize は、目標の型が IQ1 / IQ2 / IQ3_XXS のテンソルが 1 つでもあれば(写すだけのテンソルでも)imatrix を求める
    # (src/llama-quant.cpp の前処理。埋め込みと出力層は除く)
    need = sorted({t.tensor_type.name for t in weights.reader.tensors if t.name.endswith(".weight")
                   and t.name not in ("token_embd.weight", "output.weight")} & _NEEDS_IMATRIX)
    if need and not imatrix:
        raise GneError("NEEDS_IMATRIX", f"このモデルには {', '.join(need)} のテンソルがあり、llama-quantize は imatrix が無いと"
                       "書き出しません(写すだけのテンソルでも)",
                       "元のモデルを作ったときの imatrix を --imatrix で渡すか、モデルの隣に <モデル名>.imatrix.gguf(か .dat)を"
                       "置くか、--requant q8_0 を使ってください")
    dst = Path(dst).resolve()
    mid = dst.with_name(dst.name + ".f16.part")
    rep = write_mid(mid)
    tt = dst.with_name(dst.name + ".tensor-types.txt")
    tensor_types_file(weights, tt)
    cmd = [lq, "--tensor-type-file", str(tt)]
    cwd, work = None, None
    if imatrix and neutral_imatrix:
        import shutil
        work = dst.with_name(f".{dst.name}.imatrix-work")
        work.mkdir(parents=True, exist_ok=True)
        name = "imatrix" + Path(imatrix).suffix
        try:
            (work / name).symlink_to(Path(imatrix).resolve())
        except OSError:
            shutil.copyfile(imatrix, work / name)
        cmd += ["--imatrix", name]
        cwd = str(work)
    elif imatrix:
        cmd += ["--imatrix", str(imatrix)]
    ft = weights.field("general.file_type")
    if ft is not None:
        cmd += ["--override-kv", f"general.file_type=int:{int(ft)}"]
    cmd += [str(mid), str(dst), "Q8_0"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=cwd)
        if p.returncode != 0:
            raise GneError("TOOL_FAILED", f"llama-quantize が失敗しました(rc={p.returncode})", (p.stderr or p.stdout)[-800:])
    finally:
        tt.unlink(missing_ok=True)
        if not keep_f16:
            mid.unlink(missing_ok=True)
        if work is not None:
            import shutil
            shutil.rmtree(work, ignore_errors=True)
    return {**rep, "path": str(dst), "requant": "via-f16", "bytes": dst.stat().st_size, "llama_quantize": lq,
            "intermediate_bytes": rep["bytes"]}
