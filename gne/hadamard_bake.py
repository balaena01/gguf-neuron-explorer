"""Same-size baking of projection recipes into prism.hadamard Q2_0 files (Ternary-Bonsai 2.5).

The stored weights are W_f = W · D · H (hadamard.py), packed as Q2_0: 64 values per block, one FP16 scale d per block and a
2-bit code q per value with value (q − 1)·d, q ∈ {0, 1, 2, 3} (the model uses −1, 0, +1; +2 is free in the format).

The projection edit is a LoRA ΔW = B · A in the true basis (B: output × rank, the directions; A: rank × input, the removed
amounts on the unit's columns). In the stored basis it is ΔW_f = B · A_f with A_f = A · P⁻¹ · D · H (hadamard.to_stored on
the rows of A): still rank-limited with the same output factor, so every stored column j must change by T_j = B · A_f[:, j],
a vector in span(B). What changes is the support: a head's 256 true columns (a linear-attention head's 128, a neuron's one)
spread over the whole 1024-column Hadamard block that holds them, with smaller amounts per column; a whole-layer unit
already touches every column. A Q2_0 block runs along a row, so a stored column has one value in each row's block and the
codes of one column move independently of every other column. The constraint set is therefore the same as for Inkling's
expert neurons, per stored column: match T_j inside span(B) by moving codes one step at a time, keeping the off-span change
small (inkling_bake.solve_columns, the joint projection-aware rounding). Only the columns where A_f is non-zero are touched;
the block scales are kept.

auto writes a tensor at its original type and size when the measured edit_kept ≥ KEEP_MIN and off_over_removed ≤ OFF_MAX_HDMD,
else Q8_0 (F16 if Q8_0 itself keeps less than KEEP_MIN); the rewritten tensor stays in prism.hadamard.weight_names (the
runtime keys the activation transform on the tensor, not on its type)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Q

from .inkling_bake import JOINT_TOL, basis, decode, encode, solve_columns
from .steer import GneError

KEEP_MIN = 0.9          # the edit that must survive along the directions for the original size (as for Inkling)
# Off-direction change ÷ removed component allowed at the original size. On the ternary lattice the rotated delta of a head or a
# neuron is spread over a 1024-column block, so each column gets only a few code steps and this ratio is larger than on
# Inkling (heads ~3, a neuron ~5, a whole MLP ~2.8 at edit_kept ≈ 0.99). Measured: a recipe with tensors at 2.79–5.15 baked
# at the original size matched the runtime LoRA (projections on the direction after the edit: median |baked − LoRA| = 0.086
# of the LoRA's own change; greedy replies identical in 5 of 6 prompts for 128 tokens, the 6th parted at token 123).
# 5.5 is that largest measured ratio rounded up; above it the tensor goes to Q8_0.
OFF_MAX_HDMD = 5.5
CHUNK = 2048            # stored columns per pass (32 Q2_0 blocks), to bound memory on the 17408-wide ffn_down


def _qname(t) -> str:
    """型の名前(gguf-py が Q2_0 を知らないので、gne の qtype_of が作る ExtraQuant も同じ名前で比べる)。"""
    return getattr(t.tensor_type, "name", str(t.tensor_type))


def _stats(T: np.ndarray, D: np.ndarray, Qb: np.ndarray, U: np.ndarray) -> dict:
    off = D - Qb @ (Qb.T @ D)
    return {"T2": float(np.sum(T * T)), "TD": float(np.sum(T * D)), "off2": float(np.sum(off * off)),
            "uT": U.T @ T, "uD": U.T @ D}


def _summary(acc: dict, U: np.ndarray) -> dict:
    t2, td, off2 = acc["T2"], acc["TD"], acc["off2"]
    kept = td / t2 if t2 > 0 else 1.0
    per = []
    for k in range(U.shape[1]):
        a, b = acc["uT"][k], acc["uD"][k]
        den = float(np.sum(a * a))
        per.append(float(np.sum(a * b) / den) if den > 0 else 1.0)
    return {"edit_kept": float(kept), "edit_kept_by_direction": per, "off_over_removed": float(np.sqrt(off2 / t2)) if t2 > 0 else 0.0}


def _requant_stats(Wf: np.ndarray, dW: np.ndarray, qt, Qb: np.ndarray, U: np.ndarray) -> dict:
    """Write W_f + ΔW_f with llama.cpp's quantizer of type qt and measure what the edit became (D = back − W_f)."""
    from .quant import dequantize, quantize
    W2 = Wf + dW
    raw = quantize(W2.astype(np.float32), qt)
    back = dequantize(np.frombuffer(raw, np.uint8).reshape(Wf.shape[0], -1), qt).reshape(Wf.shape)
    D = back.astype(np.float64) - Wf
    acc = _stats(dW, D, Qb, U)
    return {**_summary(acc, U), "bytes": len(raw), "_raw": raw}


def plan_tensor(weights, name: str, A: np.ndarray, B: np.ndarray, *, compare: bool = True) -> dict:
    """One tensor: the same-size write (codes moved, scales kept) and its numbers, plus llama.cpp's Q2_0 and Q8_0 for
    comparison. A (rank, n_in) and B (n_out, rank) are the LoRA factors in the true basis."""
    t = weights._tensors[name]
    if _qname(t) != "Q2_0":
        raise GneError("ARCH_UNSUPPORTED", f"{name}: 元の大きさのままの焼き込みは Q2_0 のテンソルだけです({t.tensor_type.name})")
    rows, cols = int(t.shape[1]), int(t.shape[0])
    h = weights.hadamard
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    Af = h.to_stored(name, A.astype(np.float32)).astype(np.float64) if h is not None and h.is_folded(name) else A
    amp = np.abs(Af).max(axis=0)
    cs = np.nonzero(amp > 1e-9 * max(float(amp.max()), 1e-300))[0]
    Qb = basis(B)
    raw = np.array(t.data, dtype=np.uint8).reshape(rows, -1)
    new = raw.copy()
    acc = {"T2": 0.0, "TD": 0.0, "off2": 0.0, "uT": np.zeros((B.shape[1], 0)), "uD": np.zeros((B.shape[1], 0))}
    flips = 0
    t0 = time.perf_counter()
    blocks = np.unique(cs // 64)
    for i in range(0, len(blocks), CHUNK // 64):
        bl = blocks[i:i + CHUNK // 64]
        sl = np.concatenate([np.arange(b * 18, (b + 1) * 18) for b in bl])
        rc = raw[:, sl]
        q, sc, _ = decode(rc, "Q2_0", rows, len(bl) * 64)
        gcols = np.concatenate([np.arange(b * 64, (b + 1) * 64) for b in bl])
        sel = np.nonzero(np.isin(gcols, cs))[0]
        T = B @ Af[:, gcols[sel]]
        qn, D = solve_columns(q[:, sel], sc[:, sel], "Q2_0", B, T)
        qq = q.copy()
        qq[:, sel] = qn
        flips += int(np.sum(qn != q[:, sel]))
        new[:, sl] = encode(rc, "Q2_0", rows, len(bl) * 64, qq)
        s = _stats(T, D, Qb, B)
        acc["T2"] += s["T2"]
        acc["TD"] += s["TD"]
        acc["off2"] += s["off2"]
        acc["uT"] = np.concatenate([acc["uT"], s["uT"]], axis=1)
        acc["uD"] = np.concatenate([acc["uD"], s["uD"]], axis=1)
    rec = {"tensor": name, "type": "Q2_0", "rows": rows, "cols": cols, "columns_touched": int(len(cs)),
           "codes_changed": flips, "values": rows * cols, "seconds": round(time.perf_counter() - t0, 1), **_summary(acc, B),
           "bytes": int(t.n_bytes), "_raw": new.reshape(-1).tobytes()}
    if compare:
        from .weights import _raw_f32
        Wf = _raw_f32(t).astype(np.float64)
        dW = B @ Af
        for qt, key in ((t.tensor_type, "llama_q2_0"), (Q.Q8_0, "q8_0")):
            r = _requant_stats(Wf, dW, qt, Qb, B)
            if key == "q8_0":
                rec["_raw_q8_0"] = r.pop("_raw")
            else:
                r.pop("_raw")
            rec[key] = r
        del Wf, dW
    return rec


def bake_recipe(session, heads, out: Path | None, *, requant: str = "auto", dry_run: bool = False,
                correction: bool = True, direction_layer: str = "own") -> dict:
    """Bake the projection units into a copy of the model. requant: auto (original size where the edit survives, else Q8_0),
    keep (original size everywhere), q8_0, f16. Same-size results copy the file and overwrite only the edited tensors' bytes
    (file size unchanged, every other tensor byte-identical); a type change rewrites the file. The record goes to
    <out>.gne-bake.json (the header is not touched)."""
    from .gguf_fast import rewrite_gguf
    from .headproj import ProjBuilder
    from .quant import quantize
    w = session.weights
    if w.hadamard is None:
        raise GneError("INTERNAL", "hadamard_bake は prism.hadamard のモデルだけです")
    if requant not in ("auto", "keep", "q8_0", "f16"):
        raise GneError("BAD_ARGS", f"--requant は auto / keep / q8_0 / f16 です({requant!r})")
    if not heads:
        raise GneError("BAD_RECIPE", "proj のユニットがありません")
    b = ProjBuilder(w, session.direction_set, direction_layer=direction_layer, correction=correction)
    tens = b.tensors(heads, session.warn)
    plans, replace, inplace = [], {}, True
    for name, (A, B) in sorted(tens.items()):
        t = w._tensors[name]
        if requant in ("q8_0", "f16") or _qname(t) != "Q2_0":
            qt = Q.F16 if requant == "f16" else Q.Q8_0
            from .weights import _raw_f32
            Af = w.hadamard.to_stored(name, np.asarray(A, np.float32)) if w.hadamard.is_folded(name) else A
            W2 = _raw_f32(t) + np.asarray(B, np.float32) @ np.asarray(Af, np.float32)
            raw = W2.astype(np.float16).tobytes() if qt == Q.F16 else quantize(W2, qt)
            rec = {"tensor": name, "type": t.tensor_type.name, "to": qt.name, "bytes_from": int(t.n_bytes), "bytes_to": len(raw),
                   "reason": "requested" if requant in ("q8_0", "f16") else "not Q2_0"}
            replace[name] = (qt, raw)
            inplace = False
            plans.append(rec)
            continue
        rec = plan_tensor(w, name, A, B, compare=True)
        raw_keep, raw_q8 = rec.pop("_raw"), rec.pop("_raw_q8_0", None)
        ok = rec["edit_kept"] >= KEEP_MIN and rec["off_over_removed"] <= OFF_MAX_HDMD
        if requant == "keep" or (requant == "auto" and ok):
            rec.update(to="Q2_0", bytes_from=rec["bytes"], bytes_to=rec["bytes"])
            replace[name] = (t.tensor_type, raw_keep)
        else:
            why = []
            if rec["edit_kept"] < KEEP_MIN:
                why.append(f"edit_kept {rec['edit_kept']:.3f} < {KEEP_MIN}")
            if rec["off_over_removed"] > OFF_MAX_HDMD:
                why.append(f"off_over_removed {rec['off_over_removed']:.2f} > {OFF_MAX_HDMD}")
            qt, raw = Q.Q8_0, raw_q8
            if rec["q8_0"]["edit_kept"] < KEEP_MIN:
                from .weights import _raw_f32
                Af = w.hadamard.to_stored(name, np.asarray(A, np.float32))
                raw = (_raw_f32(t) + np.asarray(B, np.float32) @ Af).astype(np.float16).tobytes()
                qt = Q.F16
                why.append(f"Q8_0 keeps only {rec['q8_0']['edit_kept']:.3f}")
            rec.update(to=qt.name, bytes_from=rec["bytes"], bytes_to=len(raw), fallback="; ".join(why))
            replace[name] = (qt, raw)
            inplace = False
        plans.append(rec)
    growth = sum(p["bytes_to"] - p["bytes_from"] for p in plans)
    out_d = {"tensors": plans, "requant": requant, "same_size": inplace, "growth_bytes": int(growth),
             "units": [p.spec() for p in heads], "joint_tol": JOINT_TOL, "keep_min": KEEP_MIN, "off_max": OFF_MAX_HDMD}
    if dry_run or out is None:
        out_d["dry_run"] = True
        return out_d
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    need = w.gguf.n_bytes + max(growth, 0) + (1 << 28)
    if free < need:
        raise GneError("NO_SPACE", f"書き出す先の空きが足りません(空き {free / 2**30:.1f} GiB、要る {need / 2**30:.1f} GiB)")
    t0 = time.perf_counter()
    if inplace:
        shutil.copyfile(w.path, out)
        with open(out, "r+b") as f:
            for name, (_, raw) in replace.items():
                f.seek(int(w._tensors[name].data_offset))
                f.write(raw)
    else:
        rewrite_gguf(w.path, out, replace)
    out_d.update(path=str(out), bytes=out.stat().st_size, write_seconds=round(time.perf_counter() - t0, 1))
    side = out.with_name(out.name + ".gne-bake.json")
    side.write_text(json.dumps({k: v for k, v in out_d.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    out_d["record"] = str(side)
    return out_d
