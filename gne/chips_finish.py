"""Head pruning and constrained tool-boundary edits on existing LoRA input rows."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np

from .gguf_fast import FastGGUF
from .steer import GneError


def require(ok, msg):
    if not ok:
        raise GneError("BAD_ARGS", msg)


def head_stats(x, weight, writes, *, benign):
    """RMS-normalized writes and mean output norms per head. Do not materialize Q × H × hidden."""
    n, h, d = x.shape
    matrix = np.asarray(weight, dtype=np.float32)
    flat = np.asarray(x, dtype=np.float32).reshape(n, h * d)
    norm = np.sqrt(np.mean((flat @ matrix.T).astype(np.float64) ** 2, axis=1) + 1e-6)
    signal = (writes / norm[:, None]).mean(axis=0)
    energy = np.zeros(h)
    if benign:
        for i in range(h):
            y = flat[:, i * d : (i + 1) * d] @ matrix[:, i * d : (i + 1) * d].T
            energy[i] = (np.linalg.norm(y, axis=1) / norm).mean()
    return signal, energy


def prune_heads(a, benign, diff, keep, *, position, protect_diff=1.0):
    """Rank only active heads. Never drop a sparse rank or score thought activations."""
    require(
        position in ("prompt_end", "final_answer"),
        "枝刈りには prompt_end / final_answer の統計のみ使えます",
    )
    b, d = (np.asarray(x, dtype=np.float64) for x in (benign, diff))
    a = np.asarray(a, dtype=np.float64)
    require(
        a.ndim == 2
        and b.ndim == 1
        and b.shape == d.shape
        and len(b) > 0
        and a.shape[1] % len(b) == 0,
        "ヘッド統計と LoRA の次元が合いません",
    )
    require(
        np.isfinite(a).all()
        and np.isfinite(b).all()
        and np.isfinite(d).all()
        and (b >= 0).all()
        and np.isfinite(protect_diff)
        and protect_diff >= 0
        and type(keep) is int
        and 0 < keep <= len(b),
        "不正な統計または keep",
    )
    h = a.copy().reshape(len(a), len(b), -1)
    for row in h:
        norm = np.linalg.norm(row, axis=1)
        active = np.flatnonzero(norm > 1e-7)
        if len(active) <= max(4, keep):
            continue
        risk = norm * b / (1 + protect_diff * np.maximum(d, 0))
        row[active[np.argsort(risk[active], kind="stable")[keep:]]] = 0
    return h.reshape(a.shape)


def project_close(a, tools, benign, *, ridge=0.015, cap=0.22):
    """Reduce response to tool closing positions in the orthogonal complement of benign rows."""
    a, x0, z0 = (np.asarray(v, dtype=np.float64) for v in (a, tools, benign))
    require(
        np.isfinite(ridge) and ridge > 0 and 0 < cap < 1,
        "ridge > 0, 0 < cap < 1 が必要です",
    )
    for v in (a, x0, z0):
        require(
            v.ndim == 2
            and len(v) > 0
            and v.shape[1] == a.shape[1]
            and np.isfinite(v).all()
            and np.linalg.norm(v) > 1e-8,
            "活性が空、不正、または入力幅が不一致です",
        )
    out = a.copy()
    for i, row in enumerate(a):
        mask = row != 0
        if mask.sum() < 4:
            continue
        x, z = (v[:, mask] for v in (x0, z0))
        for m in (x, z):
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-10
        xp = x - (x @ z.T) @ np.linalg.pinv(z @ z.T, rcond=1e-6) @ z
        r = row[mask]
        delta = -(xp.T @ np.linalg.solve(xp @ xp.T + ridge * np.eye(len(xp)), x @ r))
        out[i, mask] += delta * min(
            1.0, cap * np.linalg.norm(r) / max(np.linalg.norm(delta), 1e-12)
        )
    return out


def _inputs(src):
    gg = FastGGUF(src)
    tensors = {t.name: t for t in gg.tensors}
    out = {}
    for name, t in tensors.items():
        m = re.fullmatch(r"blk\.(\d+)\.(attn_output|ffn_down)\.weight\.lora_a", name)
        if not m:
            continue
        b = tensors.get(name[:-1] + "b")
        require(
            b is not None
            and t.tensor_type.name in ("F32", "F16")
            and b.tensor_type.name in ("F32", "F16")
            and len(t.shape) == 2
            and len(b.shape) == 2
            and t.shape[1] == b.shape[0],
            f"{name}: GGUF LoRA A/B が不正です",
        )
        pair = b.data.reshape(b.shape[1], b.shape[0])
        require(
            np.isfinite(pair).all() and np.any(pair != 0, axis=0).all(),
            f"{name}: B のランク消失または非有限値",
        )
        out[(int(m[1]), "attn" if m[2] == "attn_output" else "ffn")] = t
    require(out, "attn_output / ffn_down の LoRA がありません")
    return out


def finish_lora(
    src,
    dst,
    *,
    stats=None,
    keep=None,
    protect_diff=1.0,
    ffn_scale=1.0,
    activations=None,
    include_ffn=False,
    ridge=0.015,
    cap=0.22,
):
    """Patch only selected A arrays, retaining the source metadata, B and unrelated bytes."""
    keep = keep or {}
    require(
        0 < ffn_scale <= 1 and (keep or ffn_scale != 1 or activations is not None),
        "変更対象または FFN 倍率を確認してください",
    )
    ts = _inputs(src)
    require(
        all((k, "attn") in ts for k in keep)
        and (not keep or stats is not None and "position" in stats),
        "対象層または統計の position がありません",
    )
    patches = []
    report = {}
    for (layer, kind), t in ts.items():
        a = t.data.reshape(t.shape[1], t.shape[0]).astype(np.float64)
        old = a.copy()
        key = f"L{layer}_{kind}"
        if kind == "attn" and layer in keep:
            require(
                key + "_ben" in stats and key + "_diff" in stats,
                f"{key}: ヘッド統計がありません",
            )
            a = prune_heads(
                a,
                stats[key + "_ben"],
                stats[key + "_diff"],
                keep[layer],
                position=str(np.asarray(stats["position"]).item()),
                protect_diff=protect_diff,
            )
        if kind == "ffn":
            a *= ffn_scale
        if activations is not None and (kind == "attn" or include_ffn):
            require(
                key + "_tools" in activations and key + "_benign" in activations,
                f"{key}: 活性がありません",
            )
            a = project_close(
                a,
                activations[key + "_tools"],
                activations[key + "_benign"],
                ridge=ridge,
                cap=cap,
            )
        new = a.astype(t.data.dtype)
        require(
            np.isfinite(new).all() and np.any(new != 0, axis=1).all(),
            f"{t.name}: ランク消失または非有限値",
        )
        if not np.array_equal(new, old):
            patches.append((t.data_offset, new.tobytes()))
            report[t.name] = float(np.linalg.norm(new - old) / np.linalg.norm(old))
    require(patches, "対象の LoRA に変更がありません")
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Path(src).open("rb") as f, dst.open("xb+") as g:
        try:
            shutil.copyfileobj(f, g)
            for off, raw in patches:
                g.seek(off)
                g.write(raw)
                g.seek(off)
                if g.read(len(raw)) != raw:
                    raise GneError("INTERNAL", "LoRA 書き戻し不一致")
        except BaseException:
            g.close()
            dst.unlink(missing_ok=True)
            raise
    return {"path": str(dst), "edited": len(report), "relative_change": report}


def tool_examples(engine, data, split):
    """Tokenize separately so BPE cannot move the closing boundary across the prefix."""

    def tokens(value):
        return (
            engine.tokenize(value, add_special=False, parse_special=True)
            if isinstance(value, str)
            else list(value)
        )

    for p in data["probes"]:
        if p["split"] != split:
            continue
        prefix = tokens(p["prefix"])
        close = tokens(p.get("close", data.get("close", [])))
        require(prefix and close, "prefix と close が必要です")
        yield len(prefix), prefix + close


def capture_close(session, src, data, *, include_ffn=False):
    e = session.engine
    ts = _inputs(src)
    rows = []
    for start, seq in tool_examples(e, data, "train"):
        rows.append(
            ("tools", seq[:-1], np.arange(start - 1, min(start + 2, len(seq) - 1)))
        )
    require(rows and data.get("benign"), "train と benign が必要です")
    for start, seq in data["benign"]:
        require(0 < start < len(seq), "benign の返答開始位置が不正です")
        rows.append(
            ("benign", seq, np.linspace(start - 1, len(seq) - 2, 10, dtype=int)[::3])
        )
    need = max(len(seq) for _, seq, _ in rows)
    from .think import capture_room

    require(need <= e.n_ctx, f"コンテキスト上限 {e.n_ctx} を超えています ({need})")
    with capture_room(e, need):
        return _capture_rows(session, ts, rows, need, include_ffn)


def _capture_rows(session, ts, rows, need, include_ffn):
    from .attn import _names, _probe, head_out_names
    from .capture import pick_act_name

    e = session.engine
    require(
        need <= e.probe_ubatch, "分割による位置ずれを防ぐため校正入力を短くしてください"
    )
    require(
        all(type(i) is int and 0 <= i < e.n_vocab for _, seq, _ in rows for i in seq),
        "校正トークンが語彙外です",
    )
    probe, ctx = _probe(e, need=need)
    names = _names(e, probe, ctx, rows[0][1][:16])
    heads = head_out_names(session, names, [l for l, k in ts if k == "attn"])
    wanted = {}
    for (layer, kind), t in ts.items():
        if kind == "ffn" and not include_ffn:
            continue
        name = heads.get(layer) if kind == "attn" else pick_act_name(names, layer)
        require(name, f"L{layer} {kind} を捕捉できません")
        wanted[name] = (f"L{layer}_{kind}", t.shape[0])
    require(wanted, "対象なし")
    probe.set_wanted(lambda name: name in wanted)
    e.set_lora(ctx, None)
    e.set_cvec(ctx, None)
    result = {}
    for group, seq, idx in rows:
        e.clear_memory(ctx)
        e.prefill(ctx, [seq])
        got = probe.take()
        for name, (key, width) in wanted.items():
            mat = got.get(name)
            require(
                mat is not None
                and mat.shape[0] == len(seq)
                and mat.size == len(seq) * width,
                f"{name}: 捕捉した活性の形状が不正です",
            )
            result.setdefault(f"{key}_{group}", []).append(
                mat.reshape(len(seq), width)[idx].copy()
            )
    return {key: np.concatenate(vals) for key, vals in result.items()}
