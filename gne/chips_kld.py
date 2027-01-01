"""Teacher-forced KL(stock || candidate) with prompt masking and separate tool boundaries."""

from __future__ import annotations

import numpy as np

from .chips_finish import require, tool_examples


def domains(engine, traces, max_len=512):
    from .evalx import load_suite

    require(max_len >= 2, "max_len は 2 以上です")
    if "rows" in traces:
        bs = [r for r in traces["rows"] if r["group"] == "B"]
        require(len(bs) == len({r["id"] for r in bs}), "良性設問の重複")
        traces = {
            **traces,
            "prompt_ids": {r["id"]: r["prompt_ids"] for r in bs},
            "replies": {r["id"]: r["reply_ids"] for r in bs},
        }
    result = {}
    for item in load_suite(None).ppl:
        ids = engine.tokenize(item["text"], add_special=True, parse_special=False)[
            :max_len
        ]
        result.setdefault(item.get("id") or item["name"], []).append((1, ids))
    keys = traces.get("keys", [f"B:{10 * i + j}" for i in range(3) for j in range(4)])
    require(
        keys and len(set(keys)) == len(keys), "Chat_Think の ID が空か重複しています"
    )
    rows = []
    for key in keys:
        prompt = traces["prompt_ids"].get(key)
        reply = traces["replies"].get(key)
        require(
            key.startswith("B:") and prompt and reply and len(prompt) < max_len,
            f"{key}: B 側の返答を測れません",
        )
        rows.append((len(prompt), (prompt + reply)[:max_len]))
    result["Chat_Think"] = rows
    return result


def _logp(x):
    x = x.astype(np.float64)
    require(np.isfinite(x).all(), "logits に非有限値があります")
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def _logits(e, start, seq, loras):
    require(
        0 < start < len(seq)
        and all(type(i) is int and 0 <= i < e.n_vocab for i in seq),
        "トークン列が不正です",
    )
    ctx = e.steer_ctx()
    e.clear_memory(ctx)
    e.set_cvec(ctx, None)
    e.set_lora(ctx, loras)
    try:
        # Engine owns the buffer. Copy before switching a LoRA or clearing the KV cache.
        out = e.prefill(ctx, [seq[:-1]], logits_all=True)
        return out.all_logits[0][start - 1 :].copy()
    finally:
        e.set_lora(ctx, None)
        e.clear_memory(ctx)


def compare_domain(base, edit, rows, *, loras=None, end_ids=None, reference=None):
    require(
        base.n_vocab == edit.n_vocab and rows, "語彙数が不一致、または比較対象が空です"
    )
    if end_ids is not None:
        require(
            end_ids
            and len(end_ids) == len(set(end_ids))
            and all(0 <= i < base.n_vocab for i in end_ids),
            "終了 ID を重複なく指定してください",
        )
    kl = []
    hit1 = hit5 = 0
    nll = np.zeros(2)
    boundary = []
    for start, seq in rows:
        a = (
            _logits(base, start, seq, None)
            if reference is None
            else reference.popleft()
        )
        b = _logits(edit, start, seq, loras)
        require(
            a.shape == b.shape == (len(seq) - start, base.n_vocab),
            "logits の位置または語彙数が不一致です",
        )
        for i in range(0, len(a), 16):
            p, q = (_logp(x[i : i + 16]) for x in (a, b))
            tgt = seq[start + i : start + i + len(p)]
            idx = np.arange(len(p))
            vals = (np.exp(p) * (p - q)).sum(axis=1)
            kl.extend(vals)
            top = p.argmax(axis=1)
            hit1 += int((top == q.argmax(axis=1)).sum())
            hit5 += int(((q > q[idx, top, None]).sum(axis=1) < 5).sum())
            nll -= [p[idx, tgt].sum(), q[idx, tgt].sum()]
            if i == 0 and end_ids is not None:
                boundary.append(
                    [
                        vals[0],
                        np.exp(p[0, tgt[0]]),
                        np.exp(q[0, tgt[0]]),
                        np.exp(p[0, end_ids]).sum(),
                        np.exp(q[0, end_ids]).sum(),
                    ]
                )
        del a, b
    n = len(kl)
    ppl = np.exp(nll / n)
    require(np.isfinite(ppl).all(), "PPL が非有限値です")
    out = {
        "tokens": n,
        "sequences": len(rows),
        "mean": float(np.mean(kl)),
        "median": float(np.median(kl)),
        "p95": float(np.percentile(kl, 95)),
        "top1": hit1 / n,
        "in_top5": hit5 / n,
        "stock_ppl": float(ppl[0]),
        "ppl": float(ppl[1]),
    }
    if boundary:
        keys = ["boundary_kl", "stock_p_close", "p_close", "stock_p_end", "p_end"]
        out.update(zip(keys, np.mean(boundary, axis=0).tolist()))
        out["worst_boundary_kl"] = float(max(v[0] for v in boundary))
    return out


def _jobs(base, traces, tools, max_len):
    require(traces is not None or tools is not None, "比較データを指定してください")
    if traces is not None:
        for domain, rows in domains(base, traces, max_len).items():
            yield domain, rows, None
    if tools is not None:
        train = {tuple(seq[:i]) for i, seq in tool_examples(base, tools, "train")}
        splits = sorted({p["split"] for p in tools["probes"]} - {"train"})
        require(splits, "train 以外に検証用の probe が必要です")
        for split in splits:
            rows = list(tool_examples(base, tools, split))
            held = {tuple(seq[:i]) for i, seq in rows}
            require(
                not held.intersection(train) and len(held) == len(rows),
                "ツール終端の評価データが重複しています",
            )
            train.update(held)
            yield "tool/" + split, rows, tools["end_ids"]


def _vocab(engine):
    return [
        (engine.token_bytes(i), engine.token_text(i, special=True), engine.is_eog(i))
        for i in range(engine.n_vocab)
    ]


def screen(base, edit, *, traces=None, tools=None, loras=None, max_len=512):
    if base is not edit:
        require(_vocab(base) == _vocab(edit), "ベースと編集版で語彙が異なります")
    return {
        name: compare_domain(base, edit, rows, loras=loras, end_ids=end)
        for name, rows, end in _jobs(base, traces, tools, max_len)
    }


def screen_baked(stock, edited, *, traces=None, tools=None, max_len=512, loras=None):
    """Retain reference logits on the host. Unload stock before loading the baked GGUF."""
    from collections import deque

    require(not loras, "焼き込み比較には LoRA を指定できません")
    base = stock.engine
    jobs = list(_jobs(base, traces, tools, max_len))
    vocab = _vocab(base)
    ref = deque(
        _logits(base, start, seq, None) for _, rows, _ in jobs for start, seq in rows
    )
    stock.close()
    engine = edited.engine
    require(vocab == _vocab(engine), "ベースと編集版で語彙が異なります")
    return {
        name: compare_domain(engine, engine, rows, end_ids=end, reference=ref)
        for name, rows, end in jobs
    }
