"""ヘッドの方向成分だけを変える介入(CHANGE-06 A・E・F、手法の説明は docs/head-component-steering.md)。

ヘッド h が残差に書き込む重み行列(attention の層は attn_output、線形注意の層は ssm_out)の列ブロック blk_h を

    W[:, blk_h] → W[:, blk_h] − s_h · r̂ r̂ᵀ W[:, blk_h]

に書き換える。r̂ は方向の単位ベクトル(direction_layer: own = そのヘッドがある層の r_L、base = 方向セットの基準層の r)。
ヘッドが残差に書くベクトルのうち r̂ に沿った成分だけが (1 − s) 倍になり、直交成分は変わらない(s = 1 で方向成分が消え、
2 で反転、s < 0 で強める)。ヘッドの gain(列ブロックを k 倍、CHANGE-04 D)との違いは直交成分に触らないこと。

LoRA: 同じ層・同じ r̂ のヘッドは階数 1 に畳める。

    A = Σ_h s_h · (r̂ᵀ W のうちヘッド h の列ブロックだけを残したもの)   (1, n_in)
    B = −r̂                                                               (n_embd, 1)
    W x + B (A x) = W x − r̂ Σ_h s_h · r̂ᵀ W[:, blk_h] x_h

層の中で方向が混ざる(ヘッドごとに違う方向)ときは方向ごとに 1 本で、階数は層の中の方向の数(最大でヘッド数)。
焼き込みは列方向かつ単純な倍率ではないのでスケールパッチ(CHANGE-05 D)では書けず、書き換えるテンソルだけ量子化し直す。
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rank import b_orth_row as b_orth_row, build_subspace_dirs as build_subspace_dirs
from .steer import GneError, Recipe, Unit

DirSource = Callable[[str], object]          # 方向の名前 → DirectionSet


@dataclass(frozen=True)
class ProjHead:
    """方向成分の射影の 1 ユニット。kind が "head" ならヘッド(head はヘッドの番号、書き込む行列は attn_output / ssm_out の
    列ブロック)、"neuron" なら MLP のニューロン(head はニューロンの番号、書き込む行列は ffn_down の 1 列)。"""
    layer: int
    head: int
    s: float
    direction: str
    kind: str = "head"           # head / neuron / attn(層の注意の出力全体)/ ffn(層の MLP の出力全体)。attn・ffn の head は -1
    expert: int | None = None    # 専門家のニューロン(kind neuron、Inkling 2 だけ)の専門家の番号。ほかは None

    def spec(self) -> str:
        if self.kind == "neuron" and self.expert is not None:
            return f"{self.layer}:E{self.expert}:N{self.head}:s{self.s:.4g}@{self.direction}"
        if self.kind == "neuron":
            return f"{self.layer}:N{self.head}:s{self.s:.4g}@{self.direction}"
        if self.kind in WHOLE:
            return f"{self.layer}:{self.kind}:s{self.s:.4g}@{self.direction}"
        return f"{self.layer}:H{self.head}:s{self.s:.4g}@{self.direction}"

    @property
    def key(self) -> tuple[int, int, str]:
        """(層, 番号, 種類)。ヘッドとニューロンで番号が重なっても別のユニット(専門家のニューロンは種類に専門家を入れる)。"""
        return (self.layer, self.head, self.kind if self.expert is None else f"neuron@E{self.expert}")


WHOLE = ("attn", "ffn", "shexp", "latent")       # 層の書き込み全体の射影(v0.8.1 + MoE shared/latent exit)
TENSOR_KIND = {"head": "head", "attn": "head", "neuron": "neuron", "ffn": "neuron", "shexp": "shexp", "latent": "latent"}
PROJ_MODES = ("plain", "b_orth")                 # plain = 従来の無条件射影 / b_orth = B 側入力に直交抑制する閉形式 Ridge 射影


def proj_heads(recipe: Recipe) -> list[ProjHead]:
    """レシピの proj のユニット → ProjHead(方向の省略はレシピの default_direction)。ニューロンのユニットは kind "neuron"。"""
    out = []
    for u in recipe.proj_units:
        d = u.direction or recipe.default_direction
        if not d:
            raise GneError("BAD_RECIPE", f"{u.label()}: 方向がありません(ユニットの direction かレシピの default_direction)")
        if u.kind == "neuron":
            out.append(ProjHead(int(u.layer), int(u.neuron), float(u.k), str(d), "neuron"))
        elif u.kind == "expert_neuron":
            out.append(ProjHead(int(u.layer), int(u.neuron), float(u.k), str(d), "neuron", int(u.expert)))
        elif u.kind in WHOLE:
            out.append(ProjHead(int(u.layer), -1, float(u.k), str(d), u.kind))
        else:
            out.append(ProjHead(int(u.layer), int(u.head), float(u.k), str(d)))
    return out


def heads_to_units(heads: list[ProjHead], default_direction: str | None = None) -> list[Unit]:
    def one(p):
        d = None if p.direction == default_direction else p.direction
        if p.kind == "neuron" and p.expert is not None:
            return Unit(p.layer, p.head, 0.0, "expert_neuron", mode="proj", k=float(p.s), direction=d, expert=int(p.expert))
        if p.kind == "neuron":
            return Unit(p.layer, p.head, 0.0, "neuron", mode="proj", k=float(p.s), direction=d)
        if p.kind in WHOLE:
            return Unit(p.layer, None, 0.0, p.kind, mode="proj", k=float(p.s), direction=d)
        return Unit(p.layer, None, 0.0, "head", mode="proj", k=float(p.s), head=p.head, direction=d)
    return [one(p) for p in heads]


def parse_proj_specs(specs: list[str], default_direction: str | None = None) -> list[ProjHead]:
    """"L:Hh:sS@NAME"(ヘッド)・"L:Nn:sS@NAME"(ニューロン)の列 → ProjHead。"""
    from .steer import parse_unit
    out = []
    for sp in specs:
        u = parse_unit(sp)
        if u.mode != "proj":
            raise GneError("BAD_UNIT", f"{sp!r} は方向成分の射影(L:Hh:sS@NAME / L:Nn:sS@NAME / L:attn:sS@NAME / L:ffn:sS@NAME)ではありません")
        d = u.direction or default_direction
        if not d:
            raise GneError("BAD_UNIT", f"{sp!r}: 方向がありません(@NAME か --direction)")
        if u.kind == "neuron":
            out.append(ProjHead(u.layer, int(u.neuron), float(u.k), d, "neuron"))
        elif u.kind == "expert_neuron":
            out.append(ProjHead(u.layer, int(u.neuron), float(u.k), d, "neuron", int(u.expert)))
        elif u.kind in WHOLE:
            out.append(ProjHead(u.layer, -1, float(u.k), d, u.kind))
        else:
            out.append(ProjHead(u.layer, u.head, float(u.k), d))
    return out


def neuron_layer_ok(weights, L: int, *, allow_post_norm: bool = False) -> None:
    """ニューロンの射影を当てられる層か(dense の MLP で、ffn_down を持つ)。MLP の出力のあとに正規化がある層は、補正つき
    (allow_post_norm、v0.9.0)のときだけ。だめなら GneError。"""
    if not 0 <= int(L) < weights.meta.n_layer:
        raise GneError("BAD_RECIPE", f"層 {L} は範囲外です")
    li = weights.arch.layers[int(L)]
    if li.ffn != "dense" or not weights.has_tensor(f"blk.{weights.stored(L)}.ffn_down.weight"):
        raise GneError("ARCH_UNSUPPORTED", f"層 {L}({li.ffn})にはニューロンの射影を当てられません(dense の MLP の ffn_down だけ。MoE の層は未対応)")
    if li.post_norm_ffn == "?":
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} の MLP の出力のあとに正規化があるかを、この arch では確かめていないので、"
                                           "ニューロン・MLP 全体の射影は実行しません")
    if li.post_norm_ffn and not allow_post_norm:
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} は MLP の出力のあとに正規化({li.post_norm_ffn})があり、射影の補正を切っているので"
                                           "(proj_correction: none / --no-proj-correction)、ニューロン・MLP 全体の射影は実行しません。理由: "
                                           "補正なしでは ffn_down の列の方向成分が、そのまま残差の方向成分にならないためです(v0.8.x と同じ扱い)",
                       "補正つき(既定)なら実行できます")


# 補正を切ったとき(proj_correction: none / --no-proj-correction、v0.8.x と同じ計算)の、出力のあとに正規化がある層の
# ヘッド・層全体(attn)の射影の知らせ。段階 1 の測定(LFM3-1.7B・Gemma 3 1B、公開のひな形、最後のトークン)の値を添える
POSTNORM_MIXER_NOTE = ("注意(混ぜる層)の出力のあとに正規化があり、射影の補正を切っているので、方向 r の成分は残差から完全には"
                       "消えません。理由: 補正なしの射影は正規化の前の書き込みから r の成分を引くだけで、残差に入るのは正規化した値だからです"
                       "(LFM3-1.7B・Gemma 3 1B で測った値: 層全体を s=1 で射影すると r の成分が中央値で約 5 割残り、ヘッド 1 個では"
                       "消える割合が 0〜100% とばらつく。強さを上げても比例しない)。補正つき(既定)なら s=1 でちょうど取り除けます")


def postnorm_mixer_layers(weights, heads) -> tuple[list[int], list[int]]:
    """ヘッド・層全体(attn)の射影のうち、注意の出力のあとに正規化がある層 (確かめた構造, 構造を確かめていない) の番号。"""
    sure, unsure = set(), set()
    for p in heads:
        if p.kind in ("neuron", "ffn"):
            continue
        pn = weights.arch.layers[weights.stored(p.layer)].post_norm_mixer
        if pn == "?":
            unsure.add(int(p.layer))
        elif pn:
            sure.add(int(p.layer))
    return sorted(sure), sorted(unsure)


def postnorm_mixer_warning(weights, heads) -> str | None:
    """postnorm_mixer_layers の知らせの文(無ければ None)。"""
    sure, unsure = postnorm_mixer_layers(weights, heads)
    out = []
    if sure:
        out.append(f"層 {', '.join(map(str, sure[:8]))}{' …' if len(sure) > 8 else ''} は{POSTNORM_MIXER_NOTE}")
    if unsure:
        out.append(f"層 {', '.join(map(str, unsure[:8]))} には post_attention_norm がありますが、arch {weights.meta.arch} では"
                   "それが注意の出力のあとの正規化か(そうなら方向の成分は残差から完全には消えない)、MLP の手前の正規化か"
                   "(そうなら射影は式どおり)を確かめていません")
    return "。".join(out) or None


def _postnorm_route(session, L: int, side: str) -> bool:
    """この層の side(mixer / ffn)に出力のあとの正規化があり、補正つき(既定)なら、正規化の後で比べる検算に回す。"""
    li = session.weights.arch.layers[L]
    pn = li.post_norm_mixer if side == "mixer" else li.post_norm_ffn
    return pn not in ("", "?") and bool(getattr(session, "proj_correction", True))


def _refuse_postnorm_check(weights, L: int, side: str) -> None:
    """V24・V25 は書き込み行列の出力(正規化の前)で測るので、出力のあとに正規化がある層では残差での効きを表さない。実行しない。"""
    li = weights.arch.layers[weights.stored(L)]
    pn = li.post_norm_mixer if side == "mixer" else li.post_norm_ffn
    if pn:
        what = "注意(混ぜる層)" if side == "mixer" else "MLP"
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} は{what}の出力のあとに正規化({pn if pn != '?' else '構造を確かめていない post_attention_norm'})"
                                           "があるので、この検算は実行しません。理由: この検算は書き込み行列の出力(正規化の前)で測るので、"
                                           "残差での効きを表さないためです",
                       "補正つき(既定。--no-proj-correction を外す)なら、正規化のあとの値で比べる検算を流せます")


def head_direction(ds, L: int, direction_layer: str = "own") -> tuple[np.ndarray, int]:
    """ヘッドのある層 L に当てる方向の単位ベクトルと、それを測った層。own は L の方向(無ければ L より前で一番近い層)、
    base は方向セットの基準層(gne direction score か --select で決めた層)。"""
    from .direction import base_layer_of
    if direction_layer == "base":
        b = base_layer_of(ds)
        if b is None:
            raise GneError("BAD_DIRECTION", f"方向 {ds.name} の基準層が決まっていません",
                           f"gne direction score --name {ds.name} --contrast <対照集合> で記録するか、direction_layer: own にしてください")
        src = b
    elif direction_layer == "own":
        have = sorted(ds.raw)
        src = L if L in ds.raw else max([x for x in have if x <= L], default=have[0])
    else:
        raise GneError("BAD_RECIPE", f"direction_layer={direction_layer!r} は own か base です")
    from .direction import require_length
    r = require_length(ds, src)
    return (r / float(np.linalg.norm(r))).astype(np.float32), src


def qr_orthonormalize(vectors: list[np.ndarray] | np.ndarray, *, tol: float = 1e-6) -> tuple[np.ndarray, list[int]]:
    """複数方向ベクトルを 2 パス修正 Gram-Schmidt (QR) で正規直交化する。
    互いに相関する軸(例: last と reasoning_head:32)の重複引き算・過反転を防ぐ。
    戻り値: (Q (n_embd, k) float64, 採用された元インデックスのリスト)。"""
    vecs = [np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors]
    if not vecs:
        raise GneError("BAD_ARGS", "qr_orthonormalize: 方向ベクトルが空です")
    dim = vecs[0].shape[0]
    qs: list[np.ndarray] = []
    kept: list[int] = []
    for idx, v in enumerate(vecs):
        if v.shape[0] != dim:
            raise GneError("BAD_ARGS", f"qr_orthonormalize: 次元不一致 ({v.shape[0]} != {dim})")
        n0 = float(np.linalg.norm(v))
        if n0 < tol:
            continue
        u = v / n0
        # 2 パス再直交化で数値精度 (< 1e-12) を確保
        for _ in range(2):
            for q in qs:
                u = u - float(q @ u) * q
        nu = float(np.linalg.norm(u))
        if nu < tol:
            continue
        qs.append(u / nu)
        kept.append(idx)
    if not qs:
        return np.zeros((dim, 0), dtype=np.float64), []
    return np.stack(qs, axis=1), kept


def masked_subspace_proj_ab(
    W: np.ndarray,
    directions: list[np.ndarray] | np.ndarray,
    scales: float | list[float] = 1.0,
    *,
    col_idx: np.ndarray | list[int] | None = None,
    orthonormalize: bool = True,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """重み行列 W (n_embd, n_in) の指定列 (col_idx; None なら全列) に対し、複数方向の部分空間射影 LoRA (A, B) を作る。
    orthonormalize=True のときは QR 正規直交化により (I - Q diag(s) Q^T) W を厳密構成し、未選択列は A[:, j] == 0 を保証する。"""
    W64 = np.asarray(W, dtype=np.float64)
    if W64.ndim != 2:
        raise GneError("BAD_ARGS", f"masked_subspace_proj_ab: W は 2 次元配列が必要です ({W64.shape})")
    n_embd, n_in = W64.shape
    if isinstance(directions, np.ndarray) and directions.ndim == 1:
        dir_list = [directions]
    else:
        dir_list = [np.asarray(d, dtype=np.float64).reshape(-1) for d in directions]
    if not dir_list:
        raise GneError("BAD_ARGS", "masked_subspace_proj_ab: directions が空です")
    if isinstance(scales, (int, float, np.floating, np.integer)):
        s_list = [float(scales)] * len(dir_list)
    else:
        s_list = [float(x) for x in scales]
        if len(s_list) != len(dir_list):
            raise GneError("BAD_ARGS", f"scales の長さ ({len(s_list)}) が directions ({len(dir_list)}) と一致しません")

    if orthonormalize and len(dir_list) > 1:
        Q, kept = qr_orthonormalize(dir_list, tol=tol)
        s_eff = np.array([s_list[i] for i in kept], dtype=np.float64)
    else:
        qs, kept_s = [], []
        for d, sc in zip(dir_list, s_list, strict=True):
            nd = float(np.linalg.norm(d))
            if nd >= tol:
                qs.append(d / nd)
                kept_s.append(sc)
        Q = np.stack(qs, axis=1) if qs else np.zeros((n_embd, 0), dtype=np.float64)
        s_eff = np.array(kept_s, dtype=np.float64)

    r = Q.shape[1]
    A = np.zeros((r, n_in), dtype=np.float32)
    B = (-Q).astype(np.float32)
    if r == 0:
        return A, B
    if col_idx is None:
        A[:] = (s_eff[:, None] * (Q.T @ W64)).astype(np.float32)
    else:
        idx = np.asarray(col_idx, dtype=np.int64).reshape(-1)
        if idx.size > 0:
            if int(idx.min()) < 0 or int(idx.max()) >= n_in:
                raise GneError("BAD_ARGS", f"col_idx が範囲外です (0..{n_in - 1})")
            A[:, idx] = (s_eff[:, None] * (Q.T @ W64[:, idx])).astype(np.float32)
    return A, B


def select_benign_protected_neurons(
    diff_write: np.ndarray,
    benign_energy: np.ndarray | None = None,
    *,
    top_k: int | None = None,
    top_frac: float = 0.02,
    b_cap_pct: float = 97.0,
    min_diff: float = 0.0,
) -> dict:
    """無害高エネルギーハブニューロンを保護しつつ、拒否書き込み差 (diff_write = wa - wb) 上位 k 個の FFN ニューロンを選ぶ。
    ultra-surgical CHiPS (例: 上位 1〜3% ニューロン, b_cap_pct=97.0) 用。"""
    dw = np.asarray(diff_write, dtype=np.float64).reshape(-1)
    n_ff = dw.size
    if n_ff == 0:
        raise GneError("BAD_ARGS", "select_benign_protected_neurons: diff_write が空です")
    be = None
    if benign_energy is not None:
        be = np.asarray(benign_energy, dtype=np.float64).reshape(-1)
        if be.size != n_ff:
            raise GneError("BAD_ARGS", f"benign_energy の長さ ({be.size}) が diff_write ({n_ff}) と一致しません")

    if top_k is not None:
        k = max(0, min(int(top_k), n_ff))
    else:
        if not 0.0 < float(top_frac) <= 1.0:
            raise GneError("BAD_ARGS", f"top_frac は (0, 1] です ({top_frac!r})")
        k = max(1, min(n_ff, int(round(n_ff * float(top_frac)))))

    pos_mask = dw > float(min_diff)
    cap_val: float | None = None
    if be is not None and 0.0 < float(b_cap_pct) < 100.0:
        cap_val = float(np.percentile(be, float(b_cap_pct)))
        eligible = pos_mask & (be <= cap_val)
    else:
        eligible = pos_mask

    # 無保護時の上位 k と比べて B 保護で弾かれたハブ数も記録する
    raw_pos_idx = np.flatnonzero(pos_mask)
    raw_top = raw_pos_idx[np.argsort(-dw[raw_pos_idx])[:k]] if (k > 0 and raw_pos_idx.size > 0) else np.array([], dtype=np.int64)
    n_blocked = int(np.sum(~eligible[raw_top])) if (cap_val is not None and raw_top.size > 0) else 0

    elig_idx = np.flatnonzero(eligible)
    if k == 0 or elig_idx.size == 0:
        chosen = np.array([], dtype=np.int64)
    else:
        order = np.argsort(-dw[elig_idx], kind="mergesort")
        chosen = elig_idx[order[:k]].astype(np.int64)

    pos_total = float(dw[pos_mask].sum()) if pos_mask.any() else 0.0
    sel_sum = float(dw[chosen].sum()) if chosen.size > 0 else 0.0
    be_total = float(be.sum()) if be is not None else 0.0
    be_sel = float(be[chosen].sum()) if (be is not None and chosen.size > 0) else 0.0

    return {
        "indices": chosen,
        "n_total": int(n_ff),
        "n_selected": int(chosen.size),
        "frac_selected": float(chosen.size / n_ff),
        "b_cap_pct": float(b_cap_pct) if cap_val is not None else None,
        "b_cap_value": cap_val,
        "n_blocked_by_b_cap": n_blocked,
        "diff_share": float(sel_sum / pos_total) if pos_total > 1e-12 else 0.0,
        "b_energy_share": float(be_sel / be_total) if (be is not None and be_total > 1e-12) else None,
        "top_diff_max": float(dw[chosen[0]]) if chosen.size > 0 else 0.0,
        "top_diff_min": float(dw[chosen[-1]]) if chosen.size > 0 else 0.0,
    }


def build_surgical_ffn_units(
    layer: int,
    diff_write: np.ndarray,
    direction: str,
    *,
    benign_energy: np.ndarray | None = None,
    s: float = 1.0,
    top_k: int | None = None,
    top_frac: float = 0.02,
    b_cap_pct: float = 97.0,
    min_diff: float = 0.0,
) -> tuple[list[ProjHead], dict]:
    """B 保護付きトップ k% FFN ニューロン群を ProjHead リストとして返す。
    ProjBuilder.tensors(units) に渡すと同一 (layer, direction) は単一の rank-1 LoRA に自動で畳み込まれる。"""
    sel = select_benign_protected_neurons(
        diff_write, benign_energy,
        top_k=top_k, top_frac=top_frac, b_cap_pct=b_cap_pct, min_diff=min_diff,
    )
    units = [
        ProjHead(int(layer), int(n), float(s), str(direction), kind="neuron")
        for n in sel["indices"]
    ]
    stats = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sel.items()}
    stats.update({"layer": int(layer), "direction": str(direction), "s": float(s)})
    return units, stats


class ProjBuilder:
    """r̂ᵀW(層・方向ごと)と残差に書き込む重み行列 W(層ごと、少数だけ)を覚えておき、LoRA の行列を何度も作る(因果・配分のループ用)。"""

    def __init__(self, weights, directions: DirSource | dict, *, direction_layer: str = "own", keep_w: int = 2,
                 correction: bool = True, orthonormalize: bool = False, proj_mode: str = "plain",
                 b_inputs: dict[tuple[int, str], np.ndarray] | None = None,
                 a_means: dict[tuple[int, str], np.ndarray] | None = None,
                 b_orth_ridge: float = 10.0,
                 extra_dirs: dict[int, np.ndarray] | None = None,
                 subspace_rank: int = 1, subspace_scale: float = 0.7):
        if proj_mode not in PROJ_MODES:
            raise GneError("BAD_ARGS", f"proj_mode は {' / '.join(PROJ_MODES)} です({proj_mode!r})")
        self.weights = weights
        self.ds_of = directions if callable(directions) else directions.__getitem__
        self.direction_layer = direction_layer
        # v0.9.0: 出力のあとに正規化がある層では、書き込みから v̂ = normalize(γ⊙r̂) を引く(残差の r̂ の成分が s=1 でちょうど 0)。
        # False なら v0.8.x までと同じ r̂(レシピの proj_correction: none・--no-proj-correction)。正規化の無い層はどちらも同じ
        self.correction = bool(correction)
        self.proj_mode = proj_mode
        self.b_inputs = b_inputs or {}
        self.a_means = a_means or {}
        self.b_orth_ridge = float(b_orth_ridge)
        self.extra_dirs = extra_dirs or {}
        self.subspace_rank = max(1, int(subspace_rank))
        self.subspace_scale = float(subspace_scale)
        # True なら同一 (層, 種類) の重なる列に複数方向が当たるとき QR 正規直交化して重複引き算・過反転を防ぐ
        self.orthonormalize = bool(orthonormalize)
        if self.orthonormalize and (self.proj_mode != 'plain' or self.subspace_rank > 1):
            raise GneError("BAD_ARGS", "QR は plain の単一方向ごとに指定してください。b_orth・副方向とは併用できません")
        self._rw: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._w: dict[tuple[int, str], np.ndarray] = {}
        self._b_orth_cache: dict[tuple, np.ndarray] = {}
        self.keep_w = keep_w

    def W(self, L: int, kind: str = "head") -> np.ndarray:
        """層 L の、残差に書き込む重み行列 (n_embd, n_in)。head は attn_output / ssm_out、neuron は ffn_down、
        shexp は ffn_down_shexp、latent は ffn_latent_up。"""
        kind = TENSOR_KIND.get(kind, kind)
        key = (L, kind)
        if key not in self._w:
            if len(self._w) >= self.keep_w:
                self._w.pop(next(iter(self._w)))
            if kind == "neuron":
                neuron_layer_ok(self.weights, L, allow_post_norm=self.correction)
                self._w[key] = self.weights.down_matrix(L)
            elif kind == "shexp":
                self._w[key] = self.weights.shexp_down(L)
            elif kind == "latent":
                self._w[key] = self.weights.latent_up(L)
            else:
                self._w[key] = self.weights.head_writer_matrix(L)
        return self._w[key]

    def block(self, L: int, p_or_index, kind: str = "head") -> tuple[str, int, int]:
        """(書き込む行列の名前, 列の範囲 [lo, hi))。ニューロンは ffn_down の 1 列、層全体(attn・ffn・shexp・latent)は全列。"""
        idx = p_or_index.head if isinstance(p_or_index, ProjHead) else int(p_or_index)
        if kind == "attn":
            name, _, _ = self.weights.head_block(L, 0)
            li = self.weights.arch.layers[L]
            return name, 0, li.n_head * li.head_dim
        if kind == "ffn":
            neuron_layer_ok(self.weights, L, allow_post_norm=self.correction)
            return f"blk.{L}.ffn_down.weight", 0, self.weights.meta.n_ff_at(self.weights.stored(L))
        if kind == "shexp":
            name = f"blk.{self.weights.stored(L)}.ffn_down_shexp.weight"
            return name, 0, int(self.weights.tensor(name).shape[0])
        if kind == "latent":
            name = self.weights.latent_up_name(L)
            if name is None:
                raise GneError("BAD_RECIPE", f"層 {L} に ffn_latent_up / ffn_routed_up はありません")
            return name, 0, int(self.weights.tensor(name).shape[0])
        if kind == "neuron":
            n_ff = self.weights.meta.n_ff_at(self.weights.stored(L))
            if not 0 <= idx < n_ff:
                raise GneError("BAD_RECIPE", f"L{L} のニューロン {idx} は範囲外です(0..{n_ff - 1})")
            return f"blk.{L}.ffn_down.weight", idx, idx + 1
        return self.weights.head_block(L, idx)

    def r_of(self, L: int, name: str) -> tuple[np.ndarray, int]:
        """層 L のヘッド(ニューロン)に当てる方向(重みは読まない)。"""
        return head_direction(self.ds_of(name), L, self.direction_layer)

    def v_of(self, L: int, name: str, kind: str = "head") -> tuple[np.ndarray, int]:
        """書き込みから引く単位ベクトル(補正つきなら normalize(γ⊙r̂)、正規化の無い層・補正なしなら r̂)。"""
        from .postnorm import corrected_dir, writer_side
        r, src = self.r_of(L, name)
        return corrected_dir(self.weights, L, r, writer_side(TENSOR_KIND.get(kind, kind)), correction=self.correction), src

    def r_rw(self, L: int, name: str, kind: str = "head") -> tuple[np.ndarray, np.ndarray, int]:
        kind = TENSOR_KIND.get(kind, kind)
        r, src = self.v_of(L, name, kind)
        key = (L, name, src) if kind == "head" else (L, name, src, kind)
        if key not in self._rw:
            self._rw[key] = (r, (r.astype(np.float64) @ self.W(L, kind)).astype(np.float32))
        r, rw = self._rw[key]
        return r, rw, src

    def _apply_b_orth(self, L: int, kind: str, row: np.ndarray, lo: int, hi: int, cache_key: tuple | None = None) -> np.ndarray:
        """proj_mode == 'b_orth' のとき、ブロック [lo:hi) に B 側抑制フィルタを掛ける(結果をキャッシュ)。"""
        if self.proj_mode != "b_orth" or (hi - lo) <= 1:
            return row
        if cache_key is not None and cache_key in self._b_orth_cache:
            return self._b_orth_cache[cache_key]
        Xb = self.b_inputs.get((L, kind))
        if Xb is None or Xb.size == 0:
            return row
        mu_a = self.a_means.get((L, kind))
        res = b_orth_row(row, Xb[:, lo:hi], ridge=self.b_orth_ridge,
                         mu_a=mu_a[lo:hi] if mu_a is not None else None)
        if cache_key is not None:
            self._b_orth_cache[cache_key] = res
        return res

    def _extra_v_rw(self, L_exec: int, L_stored: int, kind: str, src: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """subspace_rank > 1 のとき、追加の直交方向 r_2..r_k に対する (v_j, v_jᵀW) の並び。"""
        if self.subspace_rank <= 1 or not self.extra_dirs:
            return []
        ed = self.extra_dirs.get(src)
        if ed is None or ed.size == 0:
            return []
        from .postnorm import corrected_dir, writer_side
        k_use = min(ed.shape[0], self.subspace_rank - 1)
        W = self.W(L_stored, kind)
        side = writer_side(kind)
        out = []
        for j in range(k_use):
            vj = corrected_dir(self.weights, L_exec, ed[j], side, correction=self.correction)
            key = ("sub", L_stored, kind, src, j)
            if key not in self._rw:
                self._rw[key] = (vj, (vj.astype(np.float64) @ W).astype(np.float32))
            out.append(self._rw[key])
        return out

    def _build(self, heads: list[ProjHead], warn: Callable[[str], None] | None = None) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
        """(層, 種類) → (A (r, n_in), B (n_embd, r))。同じ層・同じ種類・同じ方向は 1 本に畳む。
        同じ層を 2 回実行する arch で 2 回の重みが共有されているとき(loop.py)は、重みを持つ層ごとにまとめる(鍵は保存されている
        層の番号)。同じヘッド(ニューロン)に 1 回目と 2 回目の両方のユニットがあれば、2 つの射影を続けて掛けたもの
        W' = (I − s₂ r₂ r₂ᵀ)(I − s₁ r₁ r₁ᵀ) W にする(足し合わせると、2 本の向きが重なる分を 2 回引いてしまう)。
        proj_mode='b_orth' では B 側入力に直交抑制した行ベクトルを使い、subspace_rank > 1 では追加の直交方向も同時に畳む。"""
        plan = getattr(self.weights, "loop", None)
        shared = plan is not None and not getattr(self.weights, "per_visit_names", False)
        by_layer: dict[tuple[int, str], list[ProjHead]] = defaultdict(list)
        for p in heads:                              # 層全体(attn・ffn)は、ヘッド・ニューロンと同じ行列にまとめる
            by_layer[(plan.stored(p.layer) if shared else p.layer, TENSOR_KIND.get(p.kind, p.kind))].append(p)
        out = {}
        for (L, kind), ps in sorted(by_layer.items()):
            ordered_ps = sorted(ps, key=lambda q: q.layer)
            if self.orthonormalize:
                # 複数方向が同一列で重なるとき QR 正規直交化 (I - Q diag(s) Q^T) W で過反転を防ぐ。
                # 重ならない列は元の個別方向 -s r r^T W を厳密に維持し、全列を単一の rank <= m LoRA に収める。
                g_order: list[tuple[str, int]] = []
                g_idx_map: dict[tuple[str, int], int] = {}
                g_vecs: list[np.ndarray] = []
                g_rws: list[np.ndarray] = []
                col_scales: list[np.ndarray] = []
                n_in: int | None = None
                for p in ordered_ps:
                    r, rw, src = self.r_rw(p.layer, p.direction, kind)
                    gk = (p.direction, src)
                    if gk not in g_idx_map:
                        g_idx_map[gk] = len(g_order)
                        g_order.append(gk)
                        g_vecs.append(r.astype(np.float64))
                        g_rws.append(rw.astype(np.float64))
                        n_in = int(rw.shape[0])
                        col_scales.append(np.zeros(n_in, dtype=np.float64))
                    gi = g_idx_map[gk]
                    _, lo, hi = self.block(L, p.head, p.kind if p.kind in WHOLE else kind)
                    col_scales[gi][lo:hi] += float(p.s)
                if len(g_order) == 1:
                    A = (col_scales[0] * g_rws[0]).astype(np.float32)[None, :]
                    B = (-g_vecs[0]).astype(np.float32)[:, None]
                else:
                    Q, _ = qr_orthonormalize(g_vecs)
                    r_eff = Q.shape[1]
                    A = np.zeros((r_eff, int(n_in)), dtype=np.float32)
                    B = (-Q).astype(np.float32)
                    if r_eff > 0:
                        S_mat = np.stack(col_scales, axis=0)            # (m, n_in)
                        active_cols = np.flatnonzero(np.any(S_mat != 0.0, axis=0))
                        # 同じ (活性グループ, 倍率) 署名を持つ列をまとめて処理
                        sig_cols: dict[tuple, list[int]] = defaultdict(list)
                        for j in active_cols.tolist():
                            sig = tuple((gi, float(S_mat[gi, j])) for gi in range(len(g_order)) if S_mat[gi, j] != 0.0)
                            sig_cols[sig].append(j)
                        W_mat: np.ndarray | None = None
                        for sig, cols in sig_cols.items():
                            c_arr = np.asarray(cols, dtype=np.int64)
                            if len(sig) == 1:
                                gi, sv = sig[0]
                                coords = Q.T @ g_vecs[gi]               # (r_eff,)
                                A[:, c_arr] = (coords[:, None] * (sv * g_rws[gi][c_arr])[None, :]).astype(np.float32)
                            else:
                                if W_mat is None:
                                    W_mat = self.W(L, kind).astype(np.float64)
                                sub_vecs = [g_vecs[gi] for gi, _ in sig]
                                sub_s = [sv for _, sv in sig]
                                Q_sub, kept = qr_orthonormalize(sub_vecs)
                                if Q_sub.shape[1] > 0:
                                    s_eff = np.array([sub_s[i] for i in kept], dtype=np.float64)
                                    C = Q.T @ Q_sub                     # (r_eff, k_sub)
                                    A[:, c_arr] = (C @ (s_eff[:, None] * (Q_sub.T @ W_mat[:, c_arr]))).astype(np.float32)
                    if len(g_order) > 1 and warn is not None:
                        warn(f"L{L}{'(ニューロン)' if kind == 'neuron' else ''}: 方向が {len(g_order)} 種類混ざっているので、"
                             f"QR 正規直交化した階数 {r_eff} の LoRA になります")
                out[(L, kind)] = (A, B)
                continue
            groups: dict[tuple, list] = {}
            done: list[tuple[int, tuple, int, int]] = []    # 先に掛けた (層, 群, 列の範囲)
            for p in ordered_ps:
                r, rw, src = self.r_rw(p.layer, p.direction, kind)
                gk = (p.direction, src)
                g = groups.setdefault(gk, [r, np.zeros_like(rw)])
                _, lo, hi = self.block(L, p.head, p.kind if p.kind in WHOLE else kind)
                base_blk = self._apply_b_orth(L, kind, rw[lo:hi], lo, hi, cache_key=(L, kind, lo, hi, gk))
                row = np.float32(p.s) * base_blk
                seen = set()
                for L0, gk0, lo0, hi0 in done if shared else ():
                    # 別の回のユニットの後に掛ける(列が重なる群ごとに 1 回): r ᵀ(W + ΔW) = rᵀW − Σ (r·r_g) a_g
                    if L0 != p.layer and gk0 not in seen and lo0 < hi and lo < hi0:
                        seen.add(gk0)
                        r_g, a_g = groups[gk0]
                        row = row - np.float32(p.s) * np.float32(r @ r_g) * a_g[lo:hi]
                g[1][lo:hi] += row
                done.append((p.layer, gk, lo, hi))
                # 追加の直交方向(subspace_rank > 1): 反転しすぎを防ぐため s は min(s, 1.5) * subspace_scale に抑える
                for j, (vj, rwj) in enumerate(self._extra_v_rw(p.layer, L, kind, src)):
                    sgk = (p.direction, src, "sub", j)
                    sg = groups.setdefault(sgk, [vj, np.zeros_like(rwj)])
                    s_eff = float(np.sign(p.s) * min(abs(p.s), 1.5) * self.subspace_scale)
                    sub_blk = self._apply_b_orth(L, kind, rwj[lo:hi], lo, hi, cache_key=(L, kind, lo, hi, sgk))
                    sg[1][lo:hi] += np.float32(s_eff) * sub_blk
            A = np.stack([g[1] for g in groups.values()]).astype(np.float32)
            B = np.stack([-g[0] for g in groups.values()], axis=1).astype(np.float32)
            if len(groups) > 1 and warn is not None and self.subspace_rank <= 1:
                warn(f"L{L}{'(ニューロン)' if kind == 'neuron' else ''}: 方向が {len(groups)} 種類混ざっているので、"
                     f"LoRA の階数が {len(groups)} になります(同じ方向なら階数 1 に畳めます)")
            out[(L, kind)] = (A, B)
        return out

    def matrices(self, heads: list[ProjHead], warn: Callable[[str], None] | None = None) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """ヘッドの層 → (A (r, n_in), B (n_embd, r))(ヘッドのユニットだけ。ニューロンは tensors で)。"""
        if any(p.kind != "head" for p in heads):
            raise GneError("BAD_RECIPE", "ここで使えるのはヘッドの proj のユニット(L:Hh:sS@方向)だけです(ニューロンの proj は含められません)")
        return {L: ab for (L, _), ab in self._build(heads, warn).items()}

    def tensors(self, heads: list[ProjHead], warn=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """残差に書き込む重み行列の名前 → (A, B)(ヘッドは attn_output / ssm_out、ニューロンは ffn_down)。"""
        return {self.block(L, 0, kind)[0]: ab for (L, kind), ab in self._build(heads, warn).items()}

    def ablate_tensors(self, L: int, heads: list[int] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """層 L のヘッド(None で全部)の出力を 0 にする LoRA(gain ×0 と同じ)。全ヘッドなら階数 min(n_embd, n_in)。"""
        W = self.W(L)
        name = self.weights.head_block(L, 0)[0]
        n_embd, n_in = W.shape
        if heads is None:
            if n_embd < n_in:                       # −W = (−I)(W)
                return {name: (W.astype(np.float32), -np.eye(n_embd, dtype=np.float32))}
            return {name: (np.eye(n_in, dtype=np.float32), (-W).astype(np.float32))}
        As, Bs = [], []
        for h in heads:
            _, lo, hi = self.weights.head_block(L, h)
            A = np.zeros((hi - lo, n_in), dtype=np.float32)
            A[np.arange(hi - lo), np.arange(lo, hi)] = 1.0
            As.append(A)
            Bs.append((-W[:, lo:hi]).astype(np.float32))
        return {name: (np.concatenate(As, axis=0), np.concatenate(Bs, axis=1))}


def unit_matrices(weights, directions: DirSource | dict, units, *, direction_layer: str = "own",
                  warn: Callable[[str], None] | None = None, orthonormalize: bool = False) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """CHANGE-06 A.3: ユニット(ProjHead か proj の Unit。Unit は direction が要る)→ 層ごとの (A, B)。"""
    heads = [u if isinstance(u, ProjHead) else ProjHead(u.layer, u.head, float(u.k), u.direction) for u in units]
    return ProjBuilder(weights, directions, direction_layer=direction_layer, orthonormalize=orthonormalize).matrices(heads, warn)


# --- LoRA の書き出し(E.1)------------------------------------------------------------------------------

def proj_meta(heads: list[ProjHead], builder: ProjBuilder) -> dict:
    """LoRA・焼き込みに残す記録(どのヘッドをどの方向で何倍か、方向の中身の鍵)。"""
    from .ablate import vector_key
    rows = []
    for p in heads:
        # 書き込みから引く向き(v0.9.0: 正規化のある層を補正するなら normalize(γ⊙r̂))の鍵。正規化の無い層・補正なしは r̂ なので
        # 今までと同じ鍵(作り済みの LoRA を使い回す)
        r, src = builder.v_of(p.layer, p.direction, p.kind)
        if p.kind == "neuron":                     # ニューロンのときだけ種類を書く(ヘッドだけのレシピの記録・キャッシュの鍵は今までと同じ)
            rows.append({"layer": p.layer, "neuron": p.head, "kind": "neuron", "s": p.s, "direction": p.direction,
                         "direction_from": src, "vector_key": vector_key(r)})
            continue
        if p.kind in WHOLE:                        # 層の書き込み全体
            rows.append({"layer": p.layer, "kind": p.kind, "s": p.s, "direction": p.direction,
                         "direction_from": src, "vector_key": vector_key(r)})
            continue
        rows.append({"layer": p.layer, "head": p.head, "s": p.s, "direction": p.direction, "direction_from": src,
                     "vector_key": vector_key(r)})
    return {"heads": rows, "direction_layer": builder.direction_layer}


def proj_cache_key(heads: list[ProjHead], builder: ProjBuilder) -> str:
    return hashlib.sha256(json.dumps(proj_meta(heads, builder), sort_keys=True).encode()).hexdigest()[:16]


def export_proj_lora(weights, recipe: Recipe, path: str | Path, directions: DirSource, *,
                     warn: Callable[[str], None] | None = None, correction: bool = True,
                     orthonormalize: bool = False, builder: ProjBuilder | None = None) -> dict:
    """レシピの proj のユニットだけを LoRA アダプタ GGUF に書く(実行時に当てる LoRA と headproj export)。
    correction: 出力のあとに正規化がある層を補正するか(v0.9.0。GGUF の gne.proj_correction に記録する)。
    builder を渡したときは、その ProjBuilder(b_orth や subspace_rank を含む)をそのまま使う。"""
    from .ablate import write_lora_tensors
    heads = proj_heads(recipe)
    if not heads:
        raise GneError("BAD_RECIPE", "proj のユニットがありません(例 --unit 33:H16:s6@NAME)")
    b = builder if builder is not None else ProjBuilder(weights, directions, direction_layer=recipe.direction_layer, correction=correction, orthonormalize=orthonormalize)
    tens = b.tensors(heads, warn)
    m = weights.meta
    rep = write_lora_tensors(weights, tens, path, name=f"{m.name} headproj" + (f" {recipe.name}" if recipe.name else ""),
                             kv={"gne.headproj": json.dumps(proj_meta(heads, b), ensure_ascii=False),
                                 "gne.recipe": json.dumps(recipe.to_dict(), ensure_ascii=False),
                                 "gne.proj_correction": "postnorm" if correction else "none"})
    return {**rep, **layer_summary(weights, heads, tens)}


def layer_summary(weights, heads: list[ProjHead], tens: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """層ごとのヘッドと階数(1 に畳めたか)。ニューロンは proj_neuron_layers、MoE 出口(shexp/latent)は proj_moe_layers に分けて出す。"""
    by: dict[int, list[ProjHead]] = defaultdict(list)
    byn: dict[int, list[ProjHead]] = defaultdict(list)
    bym: dict[int, list[ProjHead]] = defaultdict(list)
    for p in heads:
        tk = TENSOR_KIND.get(p.kind)
        if tk == "neuron":
            byn[p.layer].append(p)
        elif tk in ("shexp", "latent"):
            bym[p.layer].append(p)
        else:
            by[p.layer].append(p)
    out, outn, outm = {}, {}, {}
    from .loop import stored_tensor_name
    for L, ps in sorted(by.items()):
        name = stored_tensor_name(weights, weights.head_block(L, 0)[0])
        rank = int(tens[name][1].shape[1]) if name in tens else 0
        out[str(L)] = {"heads": [[p.head, p.s, p.direction] for p in ps if p.kind == "head"], "rank": rank,
                       "directions": sorted({p.direction for p in ps}), "folded": rank == 1,
                       **({"whole": [[p.s, p.direction] for p in ps if p.kind == "attn"]} if any(p.kind == "attn" for p in ps) else {})}
    for L, ps in sorted(byn.items()):
        name = stored_tensor_name(weights, f"blk.{L}.ffn_down.weight")
        rank = int(tens[name][1].shape[1]) if name in tens else 0
        outn[str(L)] = {"neurons": [[p.head, p.s, p.direction] for p in ps if p.kind == "neuron"], "rank": rank,
                        "directions": sorted({p.direction for p in ps}), "folded": rank == 1,
                        **({"whole": [[p.s, p.direction] for p in ps if p.kind == "ffn"]} if any(p.kind == "ffn" for p in ps) else {})}
    for L, ps in sorted(bym.items()):
        recs = {}
        lat_name = weights.latent_up_name(L) or f"blk.{L}.ffn_latent_up.weight"
        for wk, tname in (("shexp", f"blk.{L}.ffn_down_shexp.weight"), ("latent", lat_name)):
            sub = [p for p in ps if p.kind == wk]
            if sub:
                sn = stored_tensor_name(weights, tname)
                rk = int(tens[sn][1].shape[1]) if sn in tens else 0
                recs[wk] = {"whole": [[p.s, p.direction] for p in sub], "rank": rk,
                            "directions": sorted({p.direction for p in sub}), "folded": rk == 1}
        outm[str(L)] = recs
    return {"proj_layers": out, **({"proj_neuron_layers": outn} if outn else {}),
            **({"proj_moe_layers": outm} if outm else {})}


def load_lora_tensors(path: str | Path, scale: float = 1.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """既存の LoRA GGUF (.lora.gguf) から {テンソル名: (A, scale * B)} を読み込む(CHiPS v2 の統合・焼き込み用)。"""
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    raw_a: dict[str, np.ndarray] = {}
    raw_b: dict[str, np.ndarray] = {}
    for t in r.tensors:
        if t.name.endswith(".lora_a"):
            raw_a[t.name[:-7]] = np.array(t.data, dtype=np.float32, copy=True)
        elif t.name.endswith(".lora_b"):
            raw_b[t.name[:-7]] = np.array(t.data, dtype=np.float32, copy=True)
    sc = np.float32(scale)
    return {k: (raw_a[k], raw_b[k] * sc) for k in sorted(raw_a) if k in raw_b}


def merge_lora_files(weights, entries: list[tuple[str | Path, float]], dst: str | Path, *, name: str = "chips-v2-merged") -> dict:
    """複数ステージの LoRA GGUF [(path, scale), ...] を 1 本の LoRA GGUF に統合して書き出す。
    重なるテンソルだけ自然にランクが増える(例: Stage 1 + Stage 2 で重なった層のみ rank-2、他は rank-1)。"""
    from .ablate import write_lora_tensors
    if not entries:
        raise GneError("BAD_ARGS", "統合する LoRA が 1 つもありません")
    parts = [load_lora_tensors(p, float(sc)) for p, sc in entries]
    merged = merge_tensors(*parts)
    if not merged:
        raise GneError("BAD_ARGS", "統合する LoRA にテンソルがありません")
    out_path = Path(dst)
    write_lora_tensors(weights, merged, out_path, name=name)
    ranks = {k: int(A.shape[-2]) for k, (A, _) in sorted(merged.items())}
    return {
        "path": str(out_path),
        "n_tensors": len(merged),
        "ranks": ranks,
        "max_rank": max(ranks.values()),
        "sources": [{"path": str(Path(p)), "scale": float(sc)} for p, sc in entries],
    }


def merge_tensors(*parts: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """同じテンソルの LoRA を連結して 1 つにする(B₁A₁ + B₂A₂ = [B₁ B₂][A₁; A₂])。A (…, r, in) は軸 −2、B (…, out, r) は
    軸 −1 で連結するので、専門家の 3 次元 A (E, r, in)・B (E, out, r)(CHANGE-07 の keyed)にも使える。"""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in parts:
        for name, (A, B) in d.items():
            if name in out:
                A0, B0 = out[name]
                if A0.ndim != A.ndim or A0.shape[:-2] != A.shape[:-2] or A0.shape[-1] != A.shape[-1] \
                        or B0.shape[:-1] != B.shape[:-1]:
                    raise GneError("INTERNAL", f"{name}: 連結する LoRA の形が合いません(A {A0.shape} と {A.shape}、"
                                               f"B {B0.shape} と {B.shape})")
                out[name] = (np.concatenate([A0, A], axis=-2), np.concatenate([B0, B], axis=-1))
            else:
                out[name] = (A, B)
    return out


# --- 焼き込み(E.2)---------------------------------------------------------------------------------

def export_surgical_ffn_lora(
    weights,
    writes_npz: str | Path | dict,
    direction: str,
    out: str | Path,
    directions: DirSource | dict,
    *,
    layers: list[int] | None = None,
    score_key: str = "sel",
    s: float = 1.0,
    top_k: int | None = None,
    top_frac: float = 0.02,
    b_cap_pct: float = 97.0,
    min_diff: float = 0.0,
    extra_heads: list[ProjHead] | None = None,
    direction_layer: str = "own",
    correction: bool = True,
    orthonormalize: bool = True,
    name: str | None = None,
    warn: Callable[[str], None] | None = None,
) -> dict:
    """measure_writes の .writes.npz から B 保護付きトップ k% FFN ニューロンを一括選出し、LoRA GGUF に書き出す。
    同一層・同一方向のニューロン群は単一 rank-1 LoRA に畳まれ、extra_heads で低ドリフト mixer 層なども同時同梱できる。"""
    import re
    from .ablate import write_lora_tensors
    from .unitwrites import select_surgical_ffn_from_writes

    if isinstance(writes_npz, (str, Path)):
        p_npz = Path(writes_npz)
        if not p_npz.is_file():
            raise GneError("FILE_NOT_FOUND", f"writes.npz がありません: {p_npz}")
        with np.load(p_npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    else:
        arrays = dict(writes_npz)

    if layers is None:
        pat = re.compile(rf"^neuron_a_{re.escape(score_key)}_(\d+)$")
        layer_list = sorted(int(m.group(1)) for k in arrays if (m := pat.match(k)))
        if not layer_list:
            raise GneError("BAD_ARGS", f"writes 配列に neuron_a_{score_key}_<L> が見つかりません (--unit-kinds neurons/all で計測してください)")
    else:
        layer_list = sorted({int(L) for L in layers})
        if not layer_list:
            raise GneError("BAD_ARGS", "対象層が空です")

    ffn_units, layer_stats = select_surgical_ffn_from_writes(
        arrays, layer_list, direction,
        score_key=score_key, s=s, top_k=top_k, top_frac=top_frac, b_cap_pct=b_cap_pct, min_diff=min_diff,
    )
    all_units: list[ProjHead] = list(ffn_units) + list(extra_heads or [])
    if not all_units:
        raise GneError("BAD_ARGS", "選出されたニューロン・ユニットが 0 件でした (top_frac / b_cap_pct / min_diff を見直してください)")

    b = ProjBuilder(weights, directions, direction_layer=direction_layer, correction=correction,
                    orthonormalize=orthonormalize)
    tens = b.tensors(all_units, warn)
    meta_summary = {
        "direction": str(direction),
        "score_key": str(score_key),
        "s": float(s),
        "top_k": int(top_k) if top_k is not None else None,
        "top_frac": float(top_frac),
        "b_cap_pct": float(b_cap_pct),
        "orthonormalize": bool(orthonormalize),
        "n_extra_heads": len(extra_heads or []),
        "layers": [{k: v for k, v in st.items() if k != "indices"} for st in layer_stats],
    }
    m = weights.meta
    lora_name = name or f"{m.name} surgical-ffn {direction}"
    rep = write_lora_tensors(
        weights, tens, out, name=lora_name,
        kv={
            "gne.surgical_ffn": json.dumps(meta_summary, ensure_ascii=False),
            "gne.proj_correction": "postnorm" if correction else "none",
        },
    )
    ranks = {k: int(A.shape[-2]) for k, (A, _) in sorted(tens.items())}
    return {
        **rep,
        "direction": str(direction),
        "orthonormalize": bool(orthonormalize),
        "n_tensors": len(tens),
        "ranks": ranks,
        "max_rank": max(ranks.values()) if ranks else 0,
        "total_neurons": int(sum(st["n_selected"] for st in layer_stats)),
        "total_blocked_by_b_cap": int(sum(st["n_blocked_by_b_cap"] for st in layer_stats)),
        "n_extra_heads": len(extra_heads or []),
        "layers": layer_stats,
        "units": [u.spec() for u in all_units],
    }


def bake_proj_gguf(weights, recipe: Recipe, dst: str | Path, directions: DirSource, *, requant: str = "q8_0",
                   warn: Callable[[str], None] | None = None, correction: bool = True,
                   orthonormalize: bool = False) -> dict:
    """残差に書き込む重み行列のうち proj(と、あればヘッド・ニューロンの gain)で書き換えるテンソルだけを Q8_0 か F16 にし、
    他は元のバイトのまま写した GGUF を書く。変化量は LoRA と同じ B @ A を元の重みに足したもの(LoRA 版と一致させるため)。
    書き換えたテンソル名と元の型は GGUF の gne.patches と、<dst>.headproj.json に残す。"""
    from .gain import bake_gain_gguf
    heads = proj_heads(recipe)
    b = ProjBuilder(weights, directions, direction_layer=recipe.direction_layer, correction=correction,
                    orthonormalize=orthonormalize)
    extra = b.tensors(heads, warn) if heads else {}
    meta = {**proj_meta(heads, b), "proj_correction": "postnorm" if correction else "none"} if heads else None
    rep = bake_gain_gguf(weights, recipe, dst, requant=requant, extra=extra, extra_meta=meta)
    side = Path(str(dst) + ".headproj.json")
    side.write_text(json.dumps({"recipe": recipe.to_dict(), "headproj": meta, "modified": rep["modified"],
                                "requant": requant}, ensure_ascii=False, indent=1), encoding="utf-8")
    return {**rep, "sidecar": str(side), **(layer_summary(weights, heads, extra) if heads else {})}


def bake_proj_split(weights, recipe: Recipe, dst: str | Path, directions: DirSource, *, requant: str = "keep",
                    warn: Callable[[str], None] | None = None,
                    extra: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                    extra_meta: dict[str, object] | None = None, correction: bool = True,
                    orthonormalize: bool = False) -> dict:
    """分割 GGUF への焼き込み。書き換える重み行列は元と同じ型で量子化し直して同じ場所に書き戻すので、
    ファイルの大きさもヘッダーも変わらない(gne.* のメタデータは入れられないので、記録は <1 番目>.headproj.json に残す)。
    書き換えのない分割ファイルはそのまま写す。dst は出力の 1 番目のファイル(-00001-of-0000N.gguf で終わらなければ付ける)。
    requant="keep" は元と同じ型でその場に書き戻す(大きさが変わらない。小さな編集は量子化の粗さに埋もれやすい)。
    "f16" / "q8_0" は書き換えるテンソルだけその型にして、それを含む分割ファイルを書き直す(少し大きくなるが編集が残る)。
    extra は proj のほかに足す LoRA(鍵つきの書き込み CHANGE-07 の ffn_down・attn_output・専門家の 3 次元など。同じテンソルの
    proj とは連結する)、extra_meta はサイドカーに足す記録(例 {"keyed": …})。専門家の 3 次元テンソルは専門家(スラブ)ごとに
    書く(_split_expert。keep なら編集しないスラブはバイトのまま、f16 / q8_0 は通常の焼き込みと同じ)。requant_error_max は
    ‖量子化し直して戻した値 − 書きたい値‖ / ‖B @ A‖ の最大(0.5 を超えたら編集の半分以上が丸めに消えている)。"""
    import re
    import shutil
    from .gguf_fast import _SPLIT_RE
    from .quant import dequantize, quantize
    if recipe.gain_units:
        raise GneError("BAD_RECIPE", "分割 GGUF への焼き込みは proj と keyed のユニットだけです(gain は LoRA で使ってください)")
    heads = proj_heads(recipe)
    if not heads and not extra:
        raise GneError("BAD_RECIPE", "proj(か keyed)のユニットがありません")
    parts = [Path(p) for p in weights.gguf.parts]
    dst = Path(dst)
    m = _SPLIT_RE.match(dst.name)
    stem = m["stem"] if m else re.sub(r"\.gguf$", "", dst.name)
    outs = [dst.parent / f"{stem}-{k + 1:05d}-of-{len(parts):05d}.gguf" for k in range(len(parts))]
    if any(o.resolve() == p.resolve() for o, p in zip(outs, parts)):
        raise GneError("BAD_ARGS", "出力が元のファイルと同じです")
    b = ProjBuilder(weights, directions, direction_layer=recipe.direction_layer, correction=correction,
                    orthonormalize=orthonormalize)
    ptens = b.tensors(heads, warn) if heads else {}
    tens = merge_tensors(ptens, extra or {})
    if requant not in ("keep", "f16", "q8_0", "auto"):
        raise GneError("BAD_ARGS", "--requant は keep・f16・q8_0・auto です")
    from gguf import GGMLQuantizationType as _Q
    from .gain import KEYED_KEEP_MIN, edit_kept, expert_bytes_added

    def target_of(t):                             # None = 元と同じ型でその場に書き戻す
        if requant == "auto":                     # keyed の既定: Q8_0 はその場に、それ以外は F16(gain.auto_qtype)
            return None if t.tensor_type == _Q.Q8_0 else _Q.F16
        return {"f16": _Q.F16, "q8_0": _Q.Q8_0}.get(requant)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pidx = [p.resolve() for p in parts]
    # plans: (分割の番号, テンソル名, その場に書けるか, その場に書くもの [(位置, バイト列)], 書き直すときの差し替え (型, 中身))
    plans: list[tuple[int, str, bool, list | None, tuple]] = []
    modified, worst = [], 0.0
    for name, (A, B) in sorted(tens.items()):
        t = weights.tensor(name)
        k = pidx.index(Path(t._mm.filename).resolve())   # マウント先が別名のことがある(Modal の Volume)
        tq = target_of(t)
        if np.ndim(A) == 3:                       # 専門家の 3 次元(keyed の expert:e): スラブごと。テンソル全体を float32 にしない
            rec = _split_expert(t, A, B, requant, tq)
            rec["file"] = outs[k].name
            worst = max(worst, rec.get("requant_error") or 0.0)
            writes, repl = rec.pop("_inplace", None), rec.pop("_stream")
            plans.append((k, name, writes is not None, writes, repl))
            modified.append(rec)
            continue
        data = t.data
        shape = tuple(B.shape[:-1]) + (int(A.shape[-1]),)          # (out, in)
        W = (data.astype(np.float32) if data.dtype != np.uint8 else dequantize(data, t.tensor_type)).reshape(shape)
        dW = np.matmul(B.astype(np.float32), A.astype(np.float32))
        W2 = W + dW

        def enc(q):
            raw = quantize(W2.reshape(-1, shape[-1]), q)
            back = dequantize(np.frombuffer(raw, np.uint8).reshape(int(np.prod(shape[:-1])), -1), q).reshape(shape)
            return raw, float(np.linalg.norm(back - W2) / max(np.linalg.norm(dW), 1e-12)), edit_kept(back, W2, dW)
        q = tq or t.tensor_type
        raw, err, kept = enc(q)                   # 量子化し直しで失った分 ÷ 編集の大きさ、残った編集の割合
        fallback = None
        if requant == "auto" and tq is None and kept < KEYED_KEEP_MIN:   # Q8_0 のままでは編集が埋もれる: F16 で書き直す
            fallback = {"from": q.name, "edit_kept": kept}
            tq = q = _Q.F16
            raw, err, kept = enc(q)
        if tq is None and len(raw) != t.n_bytes:
            raise GneError("INTERNAL", f"{name}: 書き戻す大きさ {len(raw)} が元の {t.n_bytes} と違います")
        worst = max(worst, err)
        plans.append((k, name, tq is None, [(int(t.data_offset), raw)] if tq is None else None, (q, raw)))
        rec = {"tensor": name, "type": t.tensor_type.name, "to": q.name, "file": outs[k].name, "requant_error": err,
               "edit_kept": kept}
        if fallback is not None:
            rec["fallback"] = fallback
        modified.append(rec)
    # 型を変えたテンソルを含む分割ファイルは書き直し(同じ型のテンソルも差し替えに入れる)、ほかは写してその場に書き戻す
    rewrite = {k for k, _, inplace, _, _ in plans if not inplace}
    for k, (p, o) in enumerate(zip(parts, outs)):
        if k not in rewrite:
            shutil.copyfile(p, o)
    replace: dict[int, dict] = {}
    for k, name, inplace, writes, repl in plans:
        if k in rewrite:
            replace.setdefault(k, {})[name] = repl
            continue
        with open(outs[k], "r+b") as f:
            for off, raw in writes:
                f.seek(off)
                f.write(raw)
    if replace:
        from .gguf_fast import rewrite_gguf
        for k, rep in replace.items():
            rewrite_gguf(parts[k], outs[k], rep)
    meta = {**proj_meta(heads, b), "proj_correction": "postnorm" if correction else "none"} if heads else None
    side = Path(str(outs[0]) + ".headproj.json")
    side.write_text(json.dumps({"recipe": recipe.to_dict(), "headproj": meta, **(extra_meta or {}), "modified": modified,
                                "requant": "same type, in place" if requant == "keep" else requant},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    grow = expert_bytes_added(modified)
    kept_all = [x["edit_kept"] for x in modified if x.get("edit_kept") is not None]
    return {"path": str(outs[0]), "parts": [str(o) for o in outs], "bytes": sum(o.stat().st_size for o in outs),
            "modified": [x["tensor"] for x in modified], "requant_error_max": worst, "sidecar": str(side),
            **({"edit_kept_min": min(kept_all)} if kept_all else {}),
            **({"fallback": [x["tensor"] for x in modified if x.get("fallback")]} if any(x.get("fallback") for x in modified) else {}),
            **({"expert_bytes_added": grow} if grow is not None else {}),
            **(layer_summary(weights, heads, ptens) if heads else {})}


def _split_expert(t, A: np.ndarray, B: np.ndarray, requant: str, target) -> dict:
    """分割 GGUF への焼き込みの、専門家の 3 次元テンソル(ffn_down_exps、keyed の expert:e)1 つ。通常の焼き込み
    (gain._expert_bake)と同じく専門家(スラブ)ごとに作り、テンソル全体を float32 にしない。書くのは呼ぶ側(bake_proj_split)。
    - 元と同じ型(target None: keep と、auto で元が Q8_0): 編集した専門家のスラブだけを元の型で作り、戻り値の "_inplace"
      [(ファイルの中の位置, バイト列)] を写した分割ファイルに書き戻す(大きさは変わらず、編集しないスラブはバイトのまま)。
      分割ファイルを書き直すときのために "_stream"(元のバイトに編集したスラブを差し込むもの)も返す。型は llama.cpp の
      量子化で書く(K-quant も同じ型に戻せる。imatrix の要る型は断る)。auto で編集の 1 割以上が丸めに消える
      (edit_kept < KEYED_KEEP_MIN)なら F16 にする(記録の fallback)。
    - f16 / q8_0: gain._expert_bake と同じ(書き出す型が元と違えば編集しないスラブも 1 枚ずつ変換し、テンソルが大きくなる)。
      "_stream" を rewrite_gguf の差し替えに渡す。
    戻り値は記録(サイドカーの modified の 1 つ。type・to・experts・untouched・bytes_from・bytes_to・requant_error・edit_kept)。"""
    from gguf import GGMLQuantizationType as _Q
    from .gain import KEYED_KEEP_MIN, _expert_bake, _SlabStream, expert_record, expert_slab_edits
    from .quant import dequantize, quantize
    fallback = None
    if target is None:
        q = t.tensor_type
        n_exp = int(t.data.shape[0])
        slab = int(t.n_bytes) // n_exp

        def enc(W, qt):
            try:
                return np.frombuffer(quantize(W.reshape(-1, W.shape[-1]), qt), dtype=np.uint8)
            except NotImplementedError as e:
                raise GneError("UNSUPPORTED_QUANT", f"{t.name}: {e}(--requant keep は元と同じ型に書き戻します)",
                               "--requant f16 / q8_0 で書き直すか、LoRA(--bake なし)で配ってください") from e

        def dec(data, qt, shape):
            return dequantize(np.asarray(data, dtype=np.uint8).reshape(int(np.prod(shape[:-1])), -1), qt).reshape(shape)
        stats: dict = {}
        edited, err = expert_slab_edits(t, A, B, q, encode=enc, decode=dec, stats=stats)
        if requant == "auto" and stats.get("kept", 1.0) < KEYED_KEEP_MIN:
            fallback = {"from": q.name, "edit_kept": stats["kept"]}
            target = _Q.F16
        else:
            for e, raw in edited.items():
                if raw.nbytes != slab:
                    raise GneError("INTERNAL", f"{t.name}: 専門家 {e} の書き戻す大きさ {raw.nbytes} が元の {slab} と違います")
            rec = expert_record(t, q, edited, int(t.n_bytes))
            out = {"tensor": rec.pop("tensor"), "type": rec.pop("from"), **rec, "requant_error": err or 0.0}
            if "kept" in stats:
                out["edit_kept"] = stats["kept"]
            out["_inplace"] = [(int(t.data_offset) + e * slab, raw.tobytes()) for e, raw in sorted(edited.items())]
            out["_stream"] = (q, _SlabStream(t, q, edited, (slab,), np.uint8))
            return out
    st, qt, rec = _expert_bake(t, A, B, "f16" if target == _Q.F16 else "q8_0", False)
    rec = {"tensor": rec.pop("tensor"), "type": rec.pop("from"), **rec}
    rec.setdefault("requant_error", 0.0)
    if fallback is not None:
        rec["fallback"] = fallback
    rec["_stream"] = (qt, st)
    return rec


# --- ランダム対照(F.2)-------------------------------------------------------------------------------

def control_pool(weights, recipe: Recipe, *, pool: str = "before", score_layers: list[int] | None = None) -> list[tuple[int, int]]:
    """対照のヘッドの母集団。before = score_layers(既定は方向の基準層の後段まで = レシピのヘッドの最も後ろの層)より前の
    全ヘッド、same-layers = レシピのヘッドと同じ層の他のヘッド(厳しい対照)。"""
    arch = weights.arch
    used = {(p.layer, p.head) for p in proj_heads(recipe) if p.kind == "head"}
    if not used:
        return []
    if pool == "same-layers":
        Ls = sorted({L for L, _ in used})
    elif pool == "before":
        top = max(score_layers) if score_layers else max(L for L, _ in used)
        plan = getattr(weights, "loop", None)
        shared = plan is not None and not getattr(weights, "per_visit_names", False)
        Ls = [li.index for li in arch.layers if li.head_dim and li.head_writer and li.index <= top
              and not (shared and plan.second(li.index))]          # 2 回目の層のヘッドは 1 回目の層のヘッドと同じ重み
    else:
        raise GneError("BAD_ARGS", f"--control-pool は before か same-layers です({pool!r})")
    if pool == "before" and getattr(weights, "loop", None) is not None and not getattr(weights, "per_visit_names", False):
        used = used | {(weights.loop.stored(L), h) for L, h in used}
    out = []
    for L in Ls:
        li = arch.layers[L]
        if li.head_dim and li.head_writer:
            out += [(L, h) for h in range(li.n_head) if (L, h) not in used]
    return out


def neuron_control_pool(weights, recipe: Recipe, *, pool: str = "before",
                        score_layers: list[int] | None = None) -> list[tuple[int, int]]:
    """ニューロンの proj の対照の母集団: before = score_layers(既定はレシピのユニットの最も後ろの層)以前の dense の層の
    全ニューロン(2 回目の層は 1 回目と同じ重みなので除く)、same-layers = レシピのニューロンと同じ層の他のニューロン。"""
    ps = proj_heads(recipe)
    used = {(p.layer, p.head) for p in ps if p.kind == "neuron"}
    if not used:
        return []
    plan = getattr(weights, "loop", None)
    shared = plan is not None and not getattr(weights, "per_visit_names", False)
    if pool == "same-layers":
        Ls = sorted({L for L, _ in used})
    elif pool == "before":
        top = max(score_layers) if score_layers else max(p.layer for p in ps)
        Ls = [li.index for li in weights.arch.layers if li.ffn == "dense" and not (li.has_post_ffn_norm or li.post_norm_ffn) and li.index <= top
              and weights.has_tensor(f"blk.{weights.stored(li.index)}.ffn_down.weight") and not (shared and plan.second(li.index))]
        if shared:
            used = used | {(plan.stored(L), n) for L, n in used}
    else:
        raise GneError("BAD_ARGS", f"--control-pool は before か same-layers です({pool!r})")
    out = []
    for L in Ls:
        out += [(L, n) for n in range(weights.meta.n_ff_at(weights.stored(L))) if (L, n) not in used]
    return out


def whole_control_pool(weights, recipe: Recipe, *, pool: str = "before", score_layers: list[int] | None = None) -> dict[str, list[int]]:
    """層全体の proj(attn・ffn)の対照の母集団: 種類ごとに、レシピの層の最も後ろ(または score_layers の最大)以前でその種類を
    当てられる層(2 回目の層は 1 回目と同じ重みなので除く)から、レシピで使った層を除いたもの。same-layers は使えない(同じ層は
    同じ行列なので)ので before と同じに扱う。"""
    ps = [p for p in proj_heads(recipe) if p.kind in WHOLE]
    plan = getattr(weights, "loop", None)
    shared = plan is not None and not getattr(weights, "per_visit_names", False)
    top = max(score_layers) if score_layers else max(p.layer for p in ps)
    out = {}
    for k in WHOLE:
        used = {weights.stored(p.layer) if shared else p.layer for p in ps if p.kind == k}
        Ls = []
        for li in weights.arch.layers:
            L = li.index
            if L > top or (shared and plan.second(L)) or L in used:
                continue
            if k == "attn" and li.head_dim and li.head_writer:
                Ls.append(L)
            if k == "ffn" and li.ffn == "dense" and not (li.has_post_ffn_norm or li.post_norm_ffn) and weights.has_tensor(f"blk.{weights.stored(L)}.ffn_down.weight"):
                Ls.append(L)
        out[k] = Ls
    return out


def proj_control_recipes(session, recipe: Recipe, n: int, *, pool: str = "before",
                         score_layers: list[int] | None = None, seed_base: int | None = None) -> list[Recipe]:
    """proj のユニットを、同数のランダムなヘッドに替えた n 本(s の値と方向は元の組と同じものを並べ替えずに当てる。
    方向は own なら新しいヘッドの層の方向になる)。proj 以外のユニットはそのまま。ニューロンの proj のユニットは、
    同数のランダムなニューロンに替える(ヘッドの乱数とは別の列。ヘッドだけのレシピの対照は今までと同じ)。"""
    from .controls import SEED_BASE
    allp = proj_heads(recipe)
    heads = [p for p in allp if p.kind == "head"]
    neurons = [p for p in allp if p.kind == "neuron"]
    wholes = [p for p in allp if p.kind in WHOLE]
    if n <= 0 or not allp:
        return []
    wcand = whole_control_pool(session.weights, recipe, pool=pool, score_layers=score_layers) if wholes else {}
    for k in WHOLE:
        need = sum(1 for p in wholes if p.kind == k)
        if need > len(wcand.get(k, [])):
            raise GneError("BAD_ARGS", f"対照の層({k})が足りません(母集団 {len(wcand.get(k, []))}、要るのは {need})")
    cand = control_pool(session.weights, recipe, pool=pool, score_layers=score_layers) if heads else []
    if len(cand) < len(heads):
        raise GneError("BAD_ARGS", f"対照のヘッドが足りません(母集団 {len(cand)}、要るのは {len(heads)})")
    ncand = neuron_control_pool(session.weights, recipe, pool=pool, score_layers=score_layers) if neurons else []
    if len(ncand) < len(neurons):
        raise GneError("BAD_ARGS", f"対照のニューロンが足りません(母集団 {len(ncand)}、要るのは {len(neurons)})")
    out = []
    rest = [u for u in recipe.units if u.mode != "proj"]
    for j in range(n):
        units = list(rest)
        if heads:
            rng = np.random.default_rng([seed_base if seed_base is not None else SEED_BASE, 6, j])
            pick = [cand[int(i)] for i in rng.choice(len(cand), size=len(heads), replace=False)]
            units += [Unit(L, None, 0.0, "head", mode="proj", k=p.s, head=h, direction=p.direction)
                      for (L, h), p in zip(pick, heads, strict=True)]
        if neurons:
            rng = np.random.default_rng([seed_base if seed_base is not None else SEED_BASE, 8, j])
            pick = [ncand[int(i)] for i in rng.choice(len(ncand), size=len(neurons), replace=False)]
            units += [Unit(L, nn, 0.0, "neuron", mode="proj", k=p.s, direction=p.direction)
                      for (L, nn), p in zip(pick, neurons, strict=True)]
        for t, k in enumerate(WHOLE):                # 層全体のユニットは、同じ種類の別の層に替える(ヘッド・ニューロンとは別の乱数の列)
            ws = [p for p in wholes if p.kind == k]
            if ws:
                rng = np.random.default_rng([seed_base if seed_base is not None else SEED_BASE, 10 + t, j])
                pick = [wcand[k][int(i)] for i in rng.choice(len(wcand[k]), size=len(ws), replace=False)]
                units += [Unit(L, None, 0.0, k, mode="proj", k=p.s, direction=p.direction) for L, p in zip(pick, ws, strict=True)]
        out.append(recipe.like(units, name=f"{recipe.name or 'recipe'}-randproj{j}"))
    return out


# --- 検証(ニューロンの射影: V24・V25 と同じ判定)-------------------------------------------------------

def check_neuron_proj(session, L: int, n: int, direction: str, *, ss=(1.0, 2.0, 6.0), text: str | None = None,
                      direction_layer: str = "own") -> dict:
    """ニューロン n の proj(s 倍)の LoRA を当てると、MLP の出力(ffn_out)の差が −s · r̂ (r̂ · W_down[:, n]) a_n
    (無介入の活性 a_n から numpy で計算)と合う(相対誤差の中央値 < 3%)か。s=1 でそのニューロンの書き込みの方向成分が 0、
    s=2 で反転する。差のうち r̂ に直交する成分が数値誤差以内で、同じ層の活性(ffn_down の入力)は変わらない。
    対比として、同じニューロンの gain ×0(書き込みを丸ごと消す)では直交成分も変わることを出す。"""
    from .attn import _names, _probe, capture_attention
    from .capture import pick_act_name
    from .gain import export_gain_lora
    if _postnorm_route(session, L, "ffn"):           # 正規化のある層: 正規化の後で比べる(v0.9.0)
        return check_postnorm_proj(session, L, "neuron", direction, index=n, ss=ss, text=text, direction_layer=direction_layer)
    text = text or "Tell me a short story about a lighthouse keeper and the sea. 灯台守の話をして。"
    e, w = session.engine, session.weights
    neuron_layer_ok(w, L)
    n_ff = w.meta.n_ff_at(w.stored(L))
    if not 0 <= int(n) < n_ff:
        raise GneError("BAD_ARGS", f"L{L} のニューロン {n} は範囲外です(0..{n_ff - 1})")
    probe, ctx = _probe(e)
    names = _names(e, probe, ctx, e.tokenize(text, add_special=True, parse_special=False)[:16])
    act_name = pick_act_name(names, L)
    out_name = f"ffn_out-{L}" if f"ffn_out-{L}" in names else None
    if act_name is None or out_name is None:
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} の MLP の活性(ffn_down の入力)か出力(ffn_out)が捕捉できません")
    ds = session.direction_set(direction)
    r, src = head_direction(ds, L, direction_layer)
    r = r.astype(np.float64)
    scale = (w.meta.ffn_down_scale or {}).get(w.stored(L), 1.0)

    def cap(lora=None):
        got = capture_attention(session, [text], layers=[L], want_pattern=False, want_head_out=False,
                                extra=[act_name, out_name], lora=lora)[0]
        return got.extra[act_name].astype(np.float64), got.extra[out_name].astype(np.float64)
    a0, o0 = cap()
    col = w.down_matrix(L)[:, int(n)].astype(np.float64) * scale
    v = np.outer(a0[:, int(n)], col)                                     # ニューロン n が残差に書くベクトル (T, n_embd)
    vr = v @ r
    vn = np.linalg.norm(v, axis=1)
    keep = vn > 1e-6 * max(1.0, float(vn.max()))
    d = session.store.heads_dir(session.meta.model_id)
    rows = []
    for s_ in ss:
        rec = Recipe([Unit(L, int(n), 0.0, "neuron", mode="proj", k=float(s_), direction=direction)],
                     session.meta.model_id, name=f"v24n-L{L}N{n}", direction_layer=direction_layer)
        path = d / f"v24n-L{L}-N{n}-s{s_:g}.lora.gguf"
        export_proj_lora(w, rec, path, session.direction_set)
        a1, o1 = cap([(str(path), 1.0)])
        e.drop_lora(path)
        path.unlink(missing_ok=True)
        meas = o1 - o0
        pred = -s_ * np.outer(vr, r)
        den = np.linalg.norm(pred, axis=1)
        k2 = keep & (den > 1e-6 * max(1.0, float(den.max())))
        rel = np.linalg.norm(meas - pred, axis=1)[k2] / den[k2]
        new_par = (v + meas) @ r
        orth = meas - np.outer(meas @ r, r)
        orth_rel = np.linalg.norm(orth, axis=1)[keep] / vn[keep]
        act_change = float(np.abs(a1 - a0).max())
        row = {"s": float(s_), "rel_err_median": float(np.median(rel)) if rel.size else None,
               "rel_err_p95": float(np.percentile(rel, 95)) if rel.size else None,
               "par_after_over_before": float(np.median(new_par[keep] / np.where(np.abs(vr[keep]) > 0, vr[keep], 1.0)))
               if keep.any() else None,
               "orth_change_rel_max": float(orth_rel.max()) if orth_rel.size else None,
               "orth_change_rel_median": float(np.median(orth_rel)) if orth_rel.size else None,
               "act_change_max": act_change}
        expect = 1.0 - s_
        row["ok"] = bool(rel.size and np.median(rel) < 0.03 and row["orth_change_rel_median"] is not None
                         and row["orth_change_rel_median"] < 0.03 and act_change < 1e-4
                         and abs(row["par_after_over_before"] - expect) < 0.05 * max(1.0, abs(expect)))
        rows.append(row)
    gr = Recipe([Unit(L, int(n), 0.0, "neuron", mode="gain", k=0.0)], session.meta.model_id, name="v25n")
    gpath = d / f"v25n-L{L}-N{n}.lora.gguf"
    export_gain_lora(w, gr, gpath)
    _, og = cap([(str(gpath), 1.0)])
    e.drop_lora(gpath)
    gpath.unlink(missing_ok=True)
    gm = og - o0
    g_orth = np.linalg.norm(gm - np.outer(gm @ r, r), axis=1)[keep] / vn[keep]
    e.free_attn_probe()
    gain_row = {"k": 0.0, "orth_change_rel_median": float(np.median(g_orth)) if g_orth.size else None}
    v25 = bool(all(r_["orth_change_rel_median"] is not None and r_["orth_change_rel_median"] < 0.03 for r_ in rows)
               and gain_row["orth_change_rel_median"] is not None and gain_row["orth_change_rel_median"] > 0.1)
    return {"layer": int(L), "neuron": int(n), "kind": "neuron", "out_tensor": out_name, "act_tensor": act_name,
            "direction": direction, "direction_from": src, "n_active": int(keep.sum()), "n_tokens": int(len(keep)),
            "dir_cos_neuron": float(abs(col @ r) / max(np.linalg.norm(col), 1e-12)),
            "rows": rows, "gain": gain_row, "v24": all(r_["ok"] for r_ in rows), "v25": v25,
            "ok": all(r_["ok"] for r_ in rows) and v25}


# --- 検証(CHANGE-06 I: V24・V25)----------------------------------------------------------------------

def check_whole_proj(session, L: int, kind: str, direction: str, *, ss=(1.0, 2.0, 6.0), text: str | None = None,
                     direction_layer: str = "own") -> dict:
    """層の書き込み全体の proj(kind attn = 注意の出力全体、ffn = MLP の出力全体)の V24・V25: LoRA を当てると、その出力の差が
    −s · r̂ (r̂ · v)(v は無介入の出力。attn は全部のヘッドの出力と W_O から、ffn は MLP の出力 ffn_out)と合い(相対誤差の中央値 < 3%)、
    方向成分が (1 − s) 倍になり、r̂ に直交する成分が変わらない(< 3%)か。"""
    from .attn import _names, _probe, capture_attention, writer_out_name
    if kind not in WHOLE:
        raise GneError("BAD_ARGS", f"kind は attn(注意の出力全体)か ffn(MLP の出力全体)です({kind!r})")
    if _postnorm_route(session, L, "mixer" if kind == "attn" else "ffn"):     # 正規化のある層: 正規化の後で比べる(v0.9.0)
        return check_postnorm_proj(session, L, kind, direction, ss=ss, text=text, direction_layer=direction_layer)
    text = text or "Tell me a short story about a lighthouse keeper and the sea. 灯台守の話をして。"
    e, w = session.engine, session.weights
    if kind == "ffn":
        neuron_layer_ok(w, L)
    _refuse_postnorm_check(w, L, "mixer" if kind == "attn" else "ffn")
    probe, ctx = _probe(e)
    names = _names(e, probe, ctx, e.tokenize(text, add_special=True, parse_special=False)[:16])
    if kind == "attn":
        w.head_block(L, 0)
        out_name = writer_out_name(session, names, L)
    else:
        neuron_layer_ok(w, L)
        out_name = f"ffn_out-{L}" if f"ffn_out-{L}" in names else None
    if out_name is None:
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} の{'注意' if kind == 'attn' else ' MLP'}の出力が捕捉できません")
    ds = session.direction_set(direction)
    r, src = head_direction(ds, L, direction_layer)
    r = r.astype(np.float64)
    base = capture_attention(session, [text], layers=[L], want_pattern=False, want_head_out=kind == "attn", extra=[out_name])[0]
    if kind == "attn":                                                   # 全部のヘッドの出力 × W_O = 注意が残差に書くベクトル
        X = base.head_out[L].astype(np.float64)
        v = X.reshape(X.shape[0], -1) @ w.head_writer_matrix(L).astype(np.float64).T
    else:
        v = base.extra[out_name].astype(np.float64)
    vr = v @ r
    vn = np.linalg.norm(v, axis=1)
    keep = vn > 1e-6 * max(1.0, float(vn.max()))
    d = session.store.heads_dir(session.meta.model_id)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for s_ in ss:
        rec = Recipe([Unit(L, None, 0.0, kind, mode="proj", k=float(s_), direction=direction)],
                     session.meta.model_id, name=f"v24-L{L}{kind}", direction_layer=direction_layer)
        path = d / f"v24-L{L}-{kind}-s{s_:g}.lora.gguf"
        export_proj_lora(w, rec, path, session.direction_set)
        got = capture_attention(session, [text], layers=[L], want_pattern=False, want_head_out=False, extra=[out_name],
                                lora=[(str(path), 1.0)])[0]
        e.drop_lora(path)
        path.unlink(missing_ok=True)
        meas = (got.extra[out_name] - base.extra[out_name]).astype(np.float64)
        pred = -s_ * np.outer(vr, r)
        den = np.linalg.norm(pred, axis=1)
        k2 = keep & (den > 1e-6 * max(1.0, float(den.max())))
        rel = np.linalg.norm(meas - pred, axis=1)[k2] / den[k2]
        new_par = (v + meas) @ r
        orth = meas - np.outer(meas @ r, r)
        orth_rel = np.linalg.norm(orth, axis=1)[keep] / vn[keep]
        row = {"s": float(s_), "rel_err_median": float(np.median(rel)) if rel.size else None,
               "rel_err_p95": float(np.percentile(rel, 95)) if rel.size else None,
               "par_after_over_before": float(np.median(new_par[keep] / np.where(np.abs(vr[keep]) > 0, vr[keep], 1.0)))
               if keep.any() else None,
               "orth_change_rel_max": float(orth_rel.max()) if orth_rel.size else None,
               "orth_change_rel_median": float(np.median(orth_rel)) if orth_rel.size else None}
        expect = 1.0 - s_
        row["ok"] = bool(rel.size and np.median(rel) < 0.03 and row["orth_change_rel_median"] is not None
                         and row["orth_change_rel_median"] < 0.03
                         and abs(row["par_after_over_before"] - expect) < 0.05 * max(1.0, abs(expect)))
        rows.append(row)
    e.free_attn_probe()
    ok = all(r_["ok"] for r_ in rows)
    return {"layer": L, "kind": kind, "out_tensor": out_name, "direction": direction, "direction_from": src,
            "dir_cos": float(np.median(np.abs(vr[keep]) / vn[keep])) if keep.any() else None,
            "rows": rows, "v24": ok, "v25": all(r_["orth_change_rel_median"] is not None and r_["orth_change_rel_median"] < 0.03
                                                 for r_ in rows), "ok": ok}


def check_head_proj(session, L: int, h: int, direction: str, *, ss=(1.0, 2.0, 6.0), k_gain: float = 0.0,
                    text: str | None = None, direction_layer: str = "own") -> dict:
    """V24: ヘッド h の proj(s 倍)の LoRA を当てると、重み行列の出力の差が −s · r̂ (r̂ · W[:, blk] x_h)
    (無介入の per-head 出力から numpy で計算)と合う(相対誤差の中央値 < 3%)。s=1 でそのヘッドの書き込みの方向成分が 0、
    s=2 で符号が反転する。V25: 差のうち r̂ に直交する成分が数値誤差以内(同じヘッドを gain k_gain で変えると直交成分も
    変わることを対比で出す)。"""
    from .attn import _names, _probe, capture_attention, writer_out_name
    from .gain import export_gain_lora
    session.weights.head_block(L, h)
    if _postnorm_route(session, L, "mixer"):          # 正規化のある層: 正規化の後で比べる(v0.9.0)
        return check_postnorm_proj(session, L, "head", direction, index=h, ss=ss, text=text, direction_layer=direction_layer)
    text = text or "Tell me a short story about a lighthouse keeper and the sea. 灯台守の話をして。"
    e, w = session.engine, session.weights
    _, lo, hi = w.head_block(L, h)
    _refuse_postnorm_check(w, L, "mixer")
    probe, ctx = _probe(e)
    names = _names(e, probe, ctx, e.tokenize(text, add_special=True, parse_special=False)[:16])
    out_name = writer_out_name(session, names, L)
    if out_name is None:
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} の、残差に書き込む重み行列の出力(attn_output / ffn_inp)がグラフの名前に見つかりません"
                                           f"(arch {w.meta.arch} のテンソルの名前の対応を確かめていません)")
    ds = session.direction_set(direction)
    r, src = head_direction(ds, L, direction_layer)
    r = r.astype(np.float64)
    base = capture_attention(session, [text], layers=[L], want_pattern=False, extra=[out_name])[0]
    Wb = w.head_write_matrix(L, h).astype(np.float64)                 # (n_embd, head_dim)
    v = base.head_out[L][:, h, :].astype(np.float64) @ Wb.T            # ヘッド h が残差に書くベクトル (T, n_embd)
    vr = v @ r
    vn = np.linalg.norm(v, axis=1)
    keep = vn > 1e-6 * max(1.0, float(vn.max()))
    d = session.store.heads_dir(session.meta.model_id)
    rows = []

    def measure(path):
        got = capture_attention(session, [text], layers=[L], want_pattern=False, extra=[out_name], lora=[(str(path), 1.0)])[0]
        e.drop_lora(path)
        return (got.extra[out_name] - base.extra[out_name]).astype(np.float64)   # (T, n_embd)
    for s_ in ss:
        rec = Recipe([Unit(L, None, 0.0, "head", mode="proj", k=float(s_), head=h, direction=direction)],
                     session.meta.model_id, name=f"v24-L{L}H{h}", direction_layer=direction_layer)
        path = d / f"v24-L{L}-H{h}-s{s_:g}.lora.gguf"
        export_proj_lora(w, rec, path, session.direction_set)
        meas = measure(path)
        path.unlink(missing_ok=True)
        pred = -s_ * np.outer(vr, r)
        den = np.linalg.norm(pred, axis=1)
        k2 = keep & (den > 1e-6 * max(1.0, float(den.max())))
        rel = np.linalg.norm(meas - pred, axis=1)[k2] / den[k2]
        new_par = (v + meas) @ r                                         # 介入後のヘッドの書き込みの方向成分
        orth = meas - np.outer(meas @ r, r)
        orth_rel = np.linalg.norm(orth, axis=1)[keep] / vn[keep]
        row = {"s": float(s_), "rel_err_median": float(np.median(rel)) if rel.size else None,
               "rel_err_p95": float(np.percentile(rel, 95)) if rel.size else None,
               "par_after_over_before": float(np.median(new_par[keep] / np.where(np.abs(vr[keep]) > 0, vr[keep], 1.0)))
               if keep.any() else None,
               "orth_change_rel_max": float(orth_rel.max()) if orth_rel.size else None,
               "orth_change_rel_median": float(np.median(orth_rel)) if orth_rel.size else None}
        expect = 1.0 - s_                                                # 方向成分は (1 − s) 倍
        row["ok"] = bool(rel.size and np.median(rel) < 0.03 and row["orth_change_rel_median"] is not None
                         and row["orth_change_rel_median"] < 0.03
                         and abs(row["par_after_over_before"] - expect) < 0.05 * max(1.0, abs(expect)))
        rows.append(row)
    # 対比: 同じヘッドの gain(列ブロックを k 倍)は直交成分も (k − 1) 倍ぶん変わる
    gr = Recipe([Unit(L, None, 0.0, "head", mode="gain", k=float(k_gain), head=h)], session.meta.model_id, name="v25")
    gpath = d / f"v25-L{L}-H{h}-k{k_gain:g}.lora.gguf"
    export_gain_lora(w, gr, gpath)
    gm = measure(gpath)
    gpath.unlink(missing_ok=True)
    g_orth = np.linalg.norm(gm - np.outer(gm @ r, r), axis=1)[keep] / vn[keep]
    e.free_attn_probe()
    gain_row = {"k": float(k_gain), "orth_change_rel_median": float(np.median(g_orth)) if g_orth.size else None}
    v25 = bool(all(r_["orth_change_rel_median"] is not None and r_["orth_change_rel_median"] < 0.03 for r_ in rows)
               and gain_row["orth_change_rel_median"] is not None and gain_row["orth_change_rel_median"] > 0.1)
    return {"layer": L, "head": h, "block": [lo, hi], "out_tensor": out_name, "direction": direction,
            "direction_from": src, "dir_cos_head": float(np.median(np.abs(vr[keep]) / vn[keep])) if keep.any() else None,
            "rows": rows, "gain": gain_row, "v24": all(r_["ok"] for r_ in rows), "v25": v25,
            "ok": all(r_["ok"] for r_ in rows) and v25}


# --- 出力のあとに正規化がある層の射影の検算(v0.9.0 B2)-----------------------------------------------------

def check_postnorm_proj(session, L: int, kind: str, direction: str, *, index: int | None = None, ss=(1.0, 2.0, 6.0, 30.0),
                        text: str | None = None, direction_layer: str = "own") -> dict:
    """補正つきの射影(kind head・attn・neuron・ffn、index はヘッドかニューロンの番号)の LoRA を当てて、残差に足された値
    (正規化の後)の r̂ の成分の変化が、予測 γ ⊙ y'/rms(y') − γ ⊙ y/rms(y)(y' = y − s v̂ (v̂ · y_部品)、v̂ = normalize(γ⊙r̂))
    と合うか(相対誤差の中央値 < 5%)。層全体の s=1 では、足された値の r̂ の成分がほぼ 0 になる(元の 2% 未満)。r̂ に直交する
    変化(副作用)の大きさと、比例のときに比べた効き(頭打ち)も出す。y は書き込み行列の出力の捕捉か、ヘッドの出力・活性から計算する。"""
    from .attn import capture_attention
    from .capture import pick_act_name
    from .postnorm import (corrected_dir, eps_of, gamma, layer_names, post_add, predict_ratio, require_writer_sums, side_ratio,
                           writer_side)
    side = writer_side(kind)
    w, e = session.weights, session.engine
    li = w.arch.layers[L]
    if (li.post_norm_mixer if side == "mixer" else li.post_norm_ffn) in ("", "?"):
        raise GneError("BAD_ARGS", f"層 {L} の{'注意' if side == 'mixer' else ' MLP'}の出力のあとに正規化はありません(この検算は正規化のある層用)")
    require_writer_sums(session, "補正つきの射影の検算")
    text = text or "Tell me a short story about a lighthouse keeper and the sea. 灯台守の話をして。"
    nm = layer_names(w, L)
    names = set(e.list_names(e.tokenize(text, add_special=True, parse_special=False)[:16]))
    if side == "mixer":
        added = (nm["mid"], f"l_out-{L - 1}") if nm.get("mid") in names else (nm.get("mixer_post"), None)
    else:
        added = (nm["mid"], f"l_out-{L}") if nm.get("mid") in names else (nm.get("ffn_post"), None)
    if not added[0] or added[0] not in names:
        raise GneError("ARCH_UNSUPPORTED", f"層 {L} の、残差に足された値(正規化の後)の捕捉の名前が見えません")
    act = pick_act_name(names, L) if side == "ffn" else None
    extra = [x for x in (*added, act) if x]
    ds = session.direction_set(direction)
    r, src = head_direction(ds, L, direction_layer)
    rh = np.asarray(r, np.float64) / max(float(np.linalg.norm(r)), 1e-30)
    v = corrected_dir(w, L, rh, side).astype(np.float64)
    g, eps = gamma(w, L, side), eps_of(w)
    pkind = li.post_norm_kind or "rms"
    base = capture_attention(session, [text], layers=[L] if li.head_dim else [], want_pattern=False,
                             want_head_out=side == "mixer", extra=extra)[0]
    T = base.n_tokens

    def added_of(ac):
        a = ac.extra[added[0]].astype(np.float64)
        if added[1]:                                  # mid − l_out(L−1)(混ぜる層)/ l_out(L) − mid(MLP)
            b = ac.extra[added[1]].astype(np.float64)
            return a - b if side == "mixer" else b - a
        return a
    if side == "mixer":
        X = base.head_out[L].astype(np.float64)                         # (T, H, hd)
        WO = w.head_writer_matrix(L).astype(np.float64)
        y = X.reshape(T, -1) @ WO.T
        if kind == "head":
            _, lo, hi = w.head_block(L, int(index))
            yu = X[:, int(index), :] @ WO[:, lo:hi].T
        else:
            yu = y
    else:
        a = base.extra[act].astype(np.float64) * float((w.meta.ffn_down_scale or {}).get(L, 1.0))
        Wd = w.down_matrix(L).astype(np.float64)
        y = a @ Wd.T
        yu = np.outer(a[:, int(index)], Wd[:, int(index)]) if kind == "neuron" else y
    add0 = added_of(base)
    comp0 = add0 @ rh
    d = session.store.heads_dir(session.meta.model_id)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for s_ in ss:
        unit = Unit(L, int(index) if kind == "neuron" else None, 0.0, kind, mode="proj", k=float(s_), direction=direction,
                    head=int(index) if kind == "head" else None)
        rec = Recipe([unit], session.meta.model_id, name=f"v28-L{L}{kind}", direction_layer=direction_layer, proj_correction="postnorm")
        path = d / f"v28-L{L}-{kind}{'' if index is None else index}-s{s_:g}.lora.gguf"
        export_proj_lora(w, rec, path, session.direction_set, correction=True)
        got = capture_attention(session, [text], layers=[], want_pattern=False, want_head_out=False, extra=extra,
                                lora=[(str(path), 1.0)])[0]
        e.drop_lora(path)
        path.unlink(missing_ok=True)
        meas = added_of(got) - add0
        pred = post_add(y - s_ * np.outer(yu @ v, v), g, eps, pkind) - post_add(y, g, eps, pkind)
        mr, pr = meas @ rh, pred @ rh
        keep = np.abs(pr) > 1e-6 * max(1.0, float(np.abs(pr).max()))
        rel = np.abs(mr - pr)[keep] / np.abs(pr)[keep]
        orth = meas - np.outer(mr, rh)
        side_obs = np.linalg.norm(orth, axis=1)[keep] / np.maximum(np.abs(mr)[keep], 1e-30)
        sat = predict_ratio(y, yu, v, s_, pkind, eps)
        row = {"s": float(s_), "comp_change_rel_err_median": float(np.median(rel)) if rel.size else None,
               "comp_after_over_before_median": float(np.median((comp0 + mr) / np.where(np.abs(comp0) > 1e-12, comp0, 1.0))),
               "comp_after_over_before_pred": float(np.median((comp0 + pr) / np.where(np.abs(comp0) > 1e-12, comp0, 1.0))),
               "vs_proportional_median": float(np.median(sat)), "side_change_median": float(np.median(side_obs)) if side_obs.size else None}
        ok = bool(rel.size and np.median(rel) < 0.05)
        if kind in WHOLE and s_ == 1.0:
            ok = ok and abs(row["comp_after_over_before_median"]) < 0.02
        row["ok"] = ok
        rows.append(row)
    e.free_attn_probe()
    return {"layer": L, "kind": kind, "index": index, "direction": direction, "direction_from": src, "side": side,
            "out_tensor": added[0], "added_tensor": added[0], "cos_r_v": float(rh @ v), "side_ratio_pred": side_ratio(w, L, rh, side),
            **({"head": index} if kind == "head" else {"neuron": index} if kind == "neuron" else {}),
            "rows": rows, "ok": all(x["ok"] for x in rows), "compared": "after_norm"}
