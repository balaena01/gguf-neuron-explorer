"""語彙のかたまりと CHiPS の順位付けに使う数値計算。設計書 §6.8(参考実装の指標を、コードを流用せず再実装)。

1 ユニット(ニューロンかランダム対照)ごとに:
- rel_push ≤ max_rel の rollout から語の集合を取る(rollout 内では 1 回だけ数える)。ベースラインに出る語は除く。
- 全ユニットの平均 mean_w に対する Poisson z: z = (count − mean_w) / sqrt(mean_w + 0.5)、count ≥ 2 のみ。
- mass = 上位 5 語の正の z の和(並べ替えのキー)。null_pct = mass がそれ未満のランダム対照の割合(1.0 = 全対照より上)。
- 補助: dose ごとの distinct-4-gram 比(反復度)・length 終了率(capped)・平均 logprob、語がどのプロンプトで出たか(per_prompt)。
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import numpy as np

_REGEX = re.compile(r"[^\W\d_]{3,}")


def rollout_words(rec: dict, word_unit: str, token_words: Sequence[str | None] | None) -> set[str]:
    if word_unit == "regex":
        return set(_REGEX.findall(rec["text"].casefold()))
    if token_words is None:
        raise ValueError("word_unit=tokens には語彙(token_words)が要ります")
    ids = rec["token_ids"][:-1] if rec.get("finish") == "eog" else rec["token_ids"]
    return {w for w in (token_words[t] for t in ids if 0 <= t < len(token_words)) if w}


def distinct4(ids: Sequence[int]) -> float:
    if len(ids) < 4:
        return 1.0
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / len(grams)


def _dose_key(d: float) -> str:
    return f"{d:+g}"


def rank_records(records: list[dict], *, word_unit: str = "tokens", token_words: Sequence[str | None] | None = None,
                 max_rel: float = 1.6, top_words: int = 5, keep_words: int = 20,
                 progress: Callable[[int, int, str], None] | None = None) -> list[dict]:
    """rollout のレコード(sweep の JSONL)→ ユニットごとの要約(mass の大きい順)。"""
    baseline_words: set[str] = set()
    units: dict[tuple[str, int], list[dict]] = defaultdict(list)
    layer = None
    for r in records:
        if r["kind"] == "baseline":
            baseline_words |= rollout_words(r, word_unit, token_words)
        else:
            units[(r["kind"], int(r["neuron"]))].append(r)
            layer = r["layer"]
    if not units:
        return []

    counts: dict[tuple[str, int], Counter] = {}
    where: dict[tuple[str, int], dict[str, set[str]]] = {}
    total: Counter = Counter()
    for i, (key, recs) in enumerate(units.items()):
        c: Counter = Counter()
        wp: dict[str, set[str]] = defaultdict(set)
        for r in recs:
            if r["rel_push"] is None or r["rel_push"] > max_rel + 1e-9:
                continue
            for w in rollout_words(r, word_unit, token_words) - baseline_words:
                c[w] += 1
                wp[w].add(r["prompt"])
        counts[key], where[key] = c, wp
        total.update(c)
        if progress and (i + 1) % 64 == 0:
            progress(i + 1, len(units), "rank")
    n_units = len(units)

    out = []
    for key, recs in units.items():
        zs = []
        for w, cnt in counts[key].items():
            if cnt < 2:
                continue
            mean = total[w] / n_units
            zs.append((w, cnt, (cnt - mean) / math.sqrt(mean + 0.5)))
        zs.sort(key=lambda x: -x[2])
        mass = float(sum(z for _, _, z in zs[:top_words] if z > 0))
        dose = {}
        for d in sorted({r["dose"] for r in recs}):
            rs = [r for r in recs if r["dose"] == d]
            dose[_dose_key(d)] = {
                "rel_push": float(np.mean([r["rel_push"] for r in rs])),
                "distinct4": float(np.mean([distinct4(r["token_ids"]) for r in rs])),
                "capped": float(np.mean([r["finish"] == "length" for r in rs])),
                "logprob": float(np.mean([np.mean(r["logprob"]) if r["logprob"] else 0.0 for r in rs])),
            }
        out.append({"kind": key[0], "neuron": key[1], "layer": layer, "z": float(zs[0][2]) if zs else 0.0,
                    "mass": mass, "null_pct": None,
                    "words": [[w, int(c), round(float(z), 3)] for w, c, z in zs[:keep_words]],
                    "per_prompt": {w: sorted(where[key][w]) for w, _, _ in zs[:keep_words]},
                    "dose": dose})

    ctrl = np.sort([u["mass"] for u in out if u["kind"] == "random"])
    for u in out:
        if not ctrl.size:
            continue
        if u["kind"] == "random":                   # 対照どうしは自分を除いて比べる
            others = ctrl.size - 1
            below = int(np.searchsorted(ctrl, u["mass"], side="left"))
            u["null_pct"] = below / others if others else None
        else:
            u["null_pct"] = float(np.searchsorted(ctrl, u["mass"], side="left") / ctrl.size)
    out.sort(key=lambda u: (-u["mass"], u["kind"], u["neuron"]))
    r = 0
    for u in out:
        if u["kind"] == "neuron":
            r += 1
            u["rank"] = r
        else:
            u["rank"] = None
    return out


# CHiPS のヘッド順位と組み合わせの評価。GGUF と DS41 の両方から使う。
def sn_epsilon(raws: np.ndarray, b_rms: np.ndarray) -> float:
    pos_b = b_rms[b_rms > 0]
    if pos_b.size:
        return max(0.1 * float(np.median(pos_b)), 1e-5)
    pos_r = np.abs(raws)[np.abs(raws) > 0]
    if pos_r.size:
        return max(0.1 * float(np.median(pos_r)), 1e-5)
    return 1e-4

def b_orth_row(w_row: np.ndarray, X_b: np.ndarray, *, ridge: float = 10.0,
               mu_a: np.ndarray | None = None, max_rescale: float = 4.0) -> np.ndarray:
    """行ベクトル w_row (d,) に閉形式の B 側抑制フィルタ M = (I + α X_bᵀ X_b)^{-1} を掛ける(学習なし)。
    Woodbury の恒等式により、入力次元 d が大きくても (m × m) の連立方程式だけで厳密解を O(m² d) で計算する。
    X_b の非ゼロ固有値平均 (‖X_b‖_F² / min(m, d)) で無次元化するため、層やモデルのスケールに依存しない。
    mu_a(A 側の平均入力)が渡されたときは、s=1 で A 側平均への効きが元の w_row · mu_a とそろうよう正の倍率で校正する。"""
    w = np.asarray(w_row, dtype=np.float64)
    X = np.asarray(X_b, dtype=np.float64)
    if ridge <= 0.0 or X.size == 0 or X.ndim != 2 or X.shape[0] == 0 or w.size <= 1:
        return w.astype(np.float32)
    m, d = X.shape
    if d != w.shape[0]:
        from .steer import GneError
        raise GneError("INTERNAL", f"b_orth_row: 入力次元が合いません (w={w.shape[0]}, X_b={d})")
    frob2 = float(np.sum(X * X))
    if frob2 <= 1e-18:
        return w.astype(np.float32)
    scale = frob2 / max(1, min(m, d))
    alpha = float(ridge) / scale
    # Solve on the smaller axis. Many prompts can outnumber the features of one head.
    dual = m <= d
    G = X @ X.T if dual else X.T @ X
    G[np.diag_indices(min(m, d))] += 1.0 / alpha
    rhs = X @ w if dual else w / alpha
    try:
        z = np.linalg.solve(G, rhs)
    except np.linalg.LinAlgError:
        z = np.linalg.lstsq(G, rhs, rcond=None)[0]
    w_out = w - (X.T @ z) if dual else z
    if mu_a is not None:
        mu = np.asarray(mu_a, dtype=np.float64)
        if mu.shape == w.shape:
            raw_dot = float(w @ mu)
            new_dot = float(w_out @ mu)
            if raw_dot * new_dot > 0.0 and abs(new_dot) > 1e-12:
                c = min(max(raw_dot / new_dot, 0.25), float(max_rescale))
                w_out = w_out * c
    return w_out.astype(np.float32)


def build_subspace_dirs(resid_a: dict[int, np.ndarray], resid_b: dict[int, np.ndarray],
                        ds, *, rank: int = 2, sn_min: float = 1.0) -> dict[int, np.ndarray]:
    """層ごとの残差標本(resid_a[L]: (n_a, d), resid_b[L]: (n_b, d))から、主方向 r₁ = ds.unit(L) に直交する
    追加方向 r₂..r_k (最大 rank−1 本、行が単位ベクトル、互いに直交)を学習なしの SVD で作る。
    B 側の分散より A 側の二乗偏差が大きい(信号対雑音比 > sn_min)軸だけを採用する。"""
    k_extra = max(0, int(rank) - 1)
    if k_extra == 0:
        return {}
    out: dict[int, np.ndarray] = {}
    for L, Xa_raw in resid_a.items():
        if L not in ds.raw or L not in resid_b:
            continue
        Xa = np.asarray(Xa_raw, dtype=np.float64)
        Xb = np.asarray(resid_b[L], dtype=np.float64)
        if Xa.ndim != 2 or Xb.ndim != 2 or Xa.shape[0] < 2 or Xb.shape[0] < 1:
            continue
        r1 = np.asarray(ds.raw[L], dtype=np.float64)
        nr = float(np.linalg.norm(r1))
        if nr <= 1e-12:
            continue
        r1 = r1 / nr
        mu_b = Xb.mean(axis=0)
        D = Xa - mu_b[None, :]
        # 主方向 r1 を除いた A 側の残差から SVD で直交軸を抽出
        D_perp = D - (D @ r1)[:, None] * r1[None, :]
        if float(np.sum(D_perp * D_perp)) <= 1e-18:
            continue
        try:
            _, svals, Vt = np.linalg.svd(D_perp, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        Xb_c = Xb - mu_b[None, :]
        basis = [r1]
        picked = []
        for idx in range(min(len(svals), k_extra + 4)):
            if len(picked) >= k_extra:
                break
            v = Vt[idx].copy()
            # 既出基底に再直交化 (Gram-Schmidt)
            for b in basis:
                v = v - float(v @ b) * b
            nv = float(np.linalg.norm(v))
            if nv <= 1e-8:
                continue
            v = v / nv
            # B 側分散に対する A 側残差エネルギー比をチェック
            a_proj = D @ v
            b_proj = Xb_c @ v
            a_energy = float(np.mean(a_proj * a_proj))
            b_var = float(np.mean(b_proj * b_proj))
            if a_energy <= sn_min * max(b_var, 1e-12):
                continue
            if float(np.mean(a_proj)) < 0.0:
                v = -v
            basis.append(v)
            picked.append(v.astype(np.float32))
        if picked:
            out[int(L)] = np.stack(picked, axis=0)
    return out


class SetScore:
    """組の物差し(A 側の下がり・B 側の変化・直交成分のずれ → 組の効きと上限)。base_* は無介入の値。"""

    def __init__(self, base_a: float, base_b: float, drift_max: float, b_move_max: float):
        self.base_a, self.base_b = float(base_a), float(base_b)
        self.gap = abs(self.base_a - self.base_b) or 1.0
        self.sign = 1.0 if self.base_a >= self.base_b else -1.0
        self.drift_max, self.b_move_max = float(drift_max), float(b_move_max)

    def point(self, alpha: float, a_mean: float, b_mean: float, b_orth: float) -> dict:
        b_delta = float(b_mean) - self.base_b
        toward = self.sign * b_delta / self.gap                     # B 側が A 側へ動いた量(差に対する割合。正 = A 側へ)
        why = "b_move" if toward > self.b_move_max else "drift" if b_orth > self.drift_max else None
        return {"alpha": float(alpha), "a_mean": float(a_mean), "b_delta": b_delta, "b_toward": toward,
                "b_orth": float(b_orth), "effect": (self.base_a - float(a_mean)) * self.sign - abs(b_delta),
                "feasible": why is None, "over": why}


def drift(base_resid: list[np.ndarray], new_resid: list[np.ndarray], r: np.ndarray) -> tuple[float, float]:
    """介入前後の残差の差 Δ の、r̂ に沿った成分と直交成分の大きさ ÷ 介入前の残差の大きさ(位置ごと、全例の平均)。"""
    par, orth = [], []
    for x0, x1 in zip(base_resid, new_resid, strict=True):
        d = x1 - x0
        p = d @ r
        o = np.linalg.norm(d - np.outer(p, r), axis=1)
        nrm = np.maximum(np.linalg.norm(x0, axis=1), 1e-12)
        par += list(np.abs(p) / nrm)
        orth += list(o / nrm)
    return (float(np.mean(par)) if par else 0.0, float(np.mean(orth)) if orth else 0.0)
