"""層ごとの構造情報(mixer の種類・head 数・MLP / MoE の構成)。別冊 UI 設計 §3。

GGUF のメタデータとテンソル名だけから組み立てる(重みは読まない)。マップの描画(§4)の材料。

判定の順番(§3.1 の表を、この版の llama.cpp で確かめて直したもの、verification.md F32):
1. `{arch}.full_attention_interval` があれば優先: (L + 1) % interval == 0 の層が attention、他は linear_attention。
2. `blk.L.ssm_*` があれば、ssm_alpha / ssm_beta(Gated DeltaNet: Qwen3.5 / Qwen3-Next)は linear_attention、
   それ以外(Mamba 系)は recurrent。Qwen3.5 の線形注意の層は attn_qkv も持つので、attn_* より先に見る。
3. attn_q / attn_qkv / attn_q_a(MLA)があれば attention。time_mix_*(RWKV)は recurrent。
4. `blk.L.shortconv.*`(LFM2・LFM3 の短い畳み込み)は conv。
5. どれも無ければ none。

出力のあとの正規化(post-norm): 混ぜる層・MLP の出力が、残差に足される前に正規化を通るか。テンソルの名前だけでは
決められない(qwen35 の post_attention_norm は MLP の手前の正規化)ので、configs/arch/residual_writers.yaml の output_norm の表
(llama.cpp のグラフを読んで書いたもの)で決める(post_norms)。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal

Mixer = Literal["attention", "linear_attention", "recurrent", "conv", "none"]
Ffn = Literal["dense", "moe", "moe+shared", "none"]


@dataclass
class LayerInfo:
    index: int
    mixer: Mixer
    n_head: int
    n_head_kv: int
    ffn: Ffn
    n_ff: int                  # dense: ffn_down の入力数 / moe: 専門家 1 個あたり
    n_expert: int
    n_expert_used: int
    n_ff_shexp: int            # shared expert の n_ff(無ければ 0)
    has_post_ffn_norm: bool
    # CHANGE-04 ヘッド: attention は n_head(Q 側)・n_head_kv、linear_attention は n_head = V ヘッド数(ssm.time_step_rank)・
    # n_head_kv = K ヘッド数(ssm.group_count)。head_dim は 1 ヘッドの出力の幅(残差に書き込む重み行列の入力 / n_head)
    head_dim: int = 0
    head_writer: str | None = None   # ヘッドの出力を残差に書く行列(attn_output / ssm_out)
    head_out: tuple[str, ...] = ()   # 残差に書き込む重み行列に入る直前のテンソル名の候補(捕捉で見えた最初のもの)
    # CHANGE-05 MoE: ルーターのバイアス(exp_probs_b、選択にだけ効く)、選び方、選んだ重みを正規化するか(メタデータに無ければ None)
    has_router_bias: bool = False
    routing: str = ""                # softmax_topk / sigmoid_topk / group_topk(MoE の層だけ)
    norm_topk: bool | None = None
    # qwen4exp: 疎な attention(上位 top_k の位置だけを見る。0 = 全位置)と n-gram 埋め込みの層
    sparse_top_k: int = 0
    has_ple: bool = False
    # 同じ層を 2 回実行する arch(sensenova_loop): 何回目か(0 = 繰り返しの外)と、重みを持つ層の番号(loop.py)
    visit: int = 0
    stored: int = -1
    # 出力のあとの正規化(post_norms): γ のテンソル名(blk.L. の後、.weight を除く)。"" = 無い、"?" = 構造を確かめていない
    # (output_norm の表に無い arch に post_attention_norm がある)。post_norm_kind は rms(RMS で割る)か scale(γ を掛けるだけ)
    post_norm_mixer: str = ""
    post_norm_ffn: str = ""
    post_norm_kind: str = ""
    # 弾性 K-loop (dory2 など): "input" / "recurrent" / "output" (通常は "")
    segment: str = ""


@dataclass
class ArchInfo:
    arch: str
    n_layer: int
    n_embd: int
    n_vocab: int
    layers: list[LayerInfo]
    grid_side: int             # シートの一辺の最大(§4.1)
    hc_streams: int = 0        # 残差の本数(hyper-connections。0 = ふつうの 1 本)
    loop: dict | None = None   # 同じ層を 2 回実行する arch の対応(loop.LoopPlan.to_dict)。ふつうは None
    mhc_streams: int = 0       # 繰り返しの各回の中の残差の本数(sensenova_loop は 2)
    inkling: dict | None = None   # Inkling 2 の層の並びと実行順の段(inkling.InklingPlan.to_dict)。ふつうは None
    elastic_loop: dict | None = None  # 弾性 K-loop (dory2 等: loop.ElasticLoopPlan.to_dict)。ふつうは None

    def to_dict(self) -> dict:
        return asdict(self)


def _per_layer(v, L: int, default: int = 0) -> int:
    if v is None:
        return default
    if isinstance(v, list):
        return int(v[L]) if L < len(v) else default
    return int(v)


def sheet_side(li: LayerInfo) -> int:
    """層の MLP シートの一辺(マップの格子)。MoE で専門家が 16 を超えるときは、専門家ごとの正方形のタイルを並べた 1 枚。"""
    if li.ffn == "dense":
        return math.ceil(math.sqrt(li.n_ff))
    if li.ffn.startswith("moe"):
        tile = math.ceil(math.sqrt(li.n_ff))
        if li.n_expert <= 16:
            return tile
        return tile * math.ceil(math.sqrt(li.n_expert))
    return 0


def post_norms(arch: str, names: set[str], table: dict | None = None) -> tuple[str, str, str]:
    """層のテンソル名(blk.L. の後)から、出力のあとの正規化の γ の名前 (混ぜる層, MLP, kind)。表(output_norm)にある arch は表で、
    無い arch は: post_ffw_norm は確かめた範囲ではどれも MLP の出力のあとなので MLP の正規化とみなす。post_attention_norm は
    MLP の手前の正規化の arch(pre_ffn_post_attention)では拾わず、どちらの表にも無ければ "?"(構造を確かめていない)。"""
    if table is None:
        from .ablate import writers_table
        table = writers_table()
    ent = (table.get("output_norm") or {}).get(arch)
    pick = lambda xs: next((x for x in xs if f"{x}.weight" in names), "")   # noqa: E731
    if ent:
        return pick(ent.get("mixer") or []), pick(ent.get("ffn") or []), ent.get("kind") or "rms"
    ffn = pick(["post_ffw_norm", "post_ffw_norm_1"])
    mixer = "" if arch in (table.get("pre_ffn_post_attention") or []) else ("?" if "post_attention_norm.weight" in names else "")
    return mixer, ffn, ("rms" if ffn or mixer else "")


def arch_info(weights) -> ArchInfo:
    m = weights.meta
    arch = m.arch
    get = weights.field
    by_layer: dict[int, dict[str, object]] = {}
    for name, t in weights._tensors.items():
        if not name.startswith("blk."):
            continue
        _, L, rest = name.split(".", 2)
        if L.isdigit():
            by_layer.setdefault(int(L), {})[rest] = t
    interval = get(f"{arch}.full_attention_interval")
    head = get(f"{arch}.attention.head_count")
    head_kv = get(f"{arch}.attention.head_count_kv")
    layers = []
    compress = get(f"{arch}.attention.compress_ratios")
    top_k = int(get(f"{arch}.attention.indexer.top_k", 0) or 0)
    ink = getattr(weights, "inkling", None)
    for L in range(m.n_layer):
        ts = by_layer.get(L, {})
        names = set(ts)

        def has(*xs, names=names):
            return any(any(n.startswith(x) for n in names) for x in xs)
        if arch == "nemochonk" and _per_layer(head_kv, L, 0) == 0 and "attn_output.weight" in ts:
            mixer: Mixer = "linear_attention"
        elif has("ssm_"):
            mixer = "linear_attention" if has("ssm_alpha", "ssm_beta") else "recurrent"
        elif has("attn_q.", "attn_qkv.", "attn_q_a."):
            mixer = "attention"
        elif has("time_mix_"):
            mixer = "recurrent"
        elif has("shortconv."):
            mixer = "conv"
        else:
            mixer = "none"
        if interval and mixer in ("attention", "linear_attention"):
            mixer = "attention" if (L + 1) % int(interval) == 0 else "linear_attention"
        if mixer == "attention":
            nh, nkv = _per_layer(head, L), _per_layer(head_kv, L, _per_layer(head, L))
        elif mixer in ("linear_attention", "recurrent"):
            nh = int(get(f"{arch}.ssm.time_step_rank", 0) or 0)
            nkv = int(get(f"{arch}.ssm.group_count", 0) or 0)
            if not nh and nkv:
                nh = nkv
        else:
            nh = nkv = 0
        shexp = ts.get("ffn_down_shexp.weight")
        n_shexp = int(shexp.shape[0]) if shexp is not None else 0
        if "ffn_down_exps.weight" in ts:
            t = ts["ffn_down_exps.weight"]                      # ne = [n_ff_exp, n_embd, n_expert]
            ffn: Ffn = "moe+shared" if n_shexp else "moe"
            n_ff, n_exp = int(t.shape[0]), int(t.shape[2]) if len(t.shape) > 2 else int(get(f"{arch}.expert_count", 0))
            used = int(get(f"{arch}.expert_used_count", 0) or 0)
        elif "ffn_down.weight" in ts:
            ffn, n_ff, n_exp, used = "dense", int(ts["ffn_down.weight"].shape[0]), 0, 0
        else:
            ffn, n_ff, n_exp, used = "none", 0, 0, 0
        if mixer == "attention":
            writer = "attn_output" if "attn_output.weight" in ts else None
        elif mixer == "linear_attention":
            writer = "ssm_out" if "ssm_out.weight" in ts else ("attn_output" if "attn_output.weight" in ts else None)
        else:
            writer = None
        wt = ts.get(f"{writer}.weight") if writer else None
        hd = int(wt.shape[0]) // nh if wt is not None and nh else 0          # ne = [n_head·head_dim, n_embd]
        outs = (("attn_gated", "kqv_out") if mixer == "attention" else ("final_output",) if mixer == "linear_attention" else ())
        bias = ffn.startswith("moe") and ("exp_probs_b.bias" in ts or "ffn_exp_probs_b.bias" in ts)
        routing = ""
        if ffn.startswith("moe"):
            gating = int(get(f"{arch}.expert_gating_func", 1) or 1)           # llama.cpp: 1 = softmax、2 = sigmoid
            routing = "group_topk" if int(get(f"{arch}.expert_group_count", 0) or 0) > 1 else \
                "sigmoid_topk" if gating == 2 else "softmax_topk"
        norm = get(f"{arch}.expert_weights_norm")
        if ink is not None and ffn.startswith("moe"):
            # Inkling 2: llama.cpp のグラフ(src/models/inkling2.cpp)は sigmoid で選び、選んだ重みを正規化する(メタデータには無い)
            routing, norm = "sigmoid_topk", True
        lp = getattr(weights, "loop", None)
        elp = getattr(weights, "elastic_loop", None)
        pn_mix, pn_ffn, pn_kind = post_norms(arch, names)
        layers.append(LayerInfo(L, mixer, nh, nkv, ffn, n_ff, n_exp, used, n_shexp,
                                "post_ffw_norm.weight" in ts, hd, writer if wt is not None else None, outs,
                                bias, routing, None if norm is None or not ffn.startswith("moe") else bool(norm),
                                top_k if mixer == "attention" and _per_layer(compress, L) else 0, has("ple_", "engram_"),
                                lp.visit(L) if lp is not None else 0, lp.stored(L) if lp is not None else L,
                                pn_mix, pn_ffn, pn_kind,
                                elp.segment(L) if elp is not None and 0 <= L < elp.n_stored else ""))
    side = max([sheet_side(li) for li in layers] + [1])
    lp = getattr(weights, "loop", None)
    elp = getattr(weights, "elastic_loop", None)
    return ArchInfo(arch, m.n_layer, m.n_embd, m.n_vocab, layers, side, int(get(f"{arch}.hyper_connection.count", 0) or 0),
                    lp.to_dict() if lp is not None else None, int(get(f"{arch}.mhc.streams", 0) or 0) if lp is not None else 0,
                    _ink_arch(weights, ink) if ink is not None else None,
                    elp.to_dict() if elp is not None else None)


def _ink_arch(weights, ink) -> dict:
    """画面に渡す Inkling 2 の段の表に、層ごとの専門家の down の重みの型を足す(焼き込みの増え方の見込みに使う)。"""
    ts = getattr(weights, "_tensors", {}) or {}
    down = [getattr(getattr(ts.get(f"blk.{L}.ffn_down_exps.weight"), "tensor_type", None), "name", None) for L in range(ink.n_stored)]
    return {**ink.to_dict(), "down_types": down}
