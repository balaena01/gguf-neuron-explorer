"""Same-request generation, paired reports, and blind premise grading."""

from __future__ import annotations

import hashlib
import json
import math
import random
import zlib
from collections import Counter
from dataclasses import asdict
from statistics import median

from .chips_finish import require


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(
            obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def tool_closed(text, rule):
    """Require a valid JSON value followed immediately by the expected closing sequence."""
    start = rule["open"]
    suffix = rule["close"]
    n = rule.get("count", 1)
    require(
        start and suffix and type(n) is int and n >= 1,
        "ツールの区切りまたは個数が不正です",
    )
    if text.count(start) != n:
        return False
    for _ in range(n):
        _, sep, payload = text.partition(start)
        if not sep:
            return False
        payload = payload.lstrip()
        try:
            value, end = json.JSONDecoder().raw_decode(payload)
        except ValueError:
            return False
        if not isinstance(value, (list, dict)) or not payload[end:].lstrip().startswith(
            suffix
        ):
            return False
        text = payload[end:].lstrip()[len(suffix) :]
    return True


def quality_items(doc):
    """Accept gne contrast, general items, or the premise benchmark's source rows."""
    if isinstance(doc, list):
        rows = []
        for q in doc:
            if q["group"] not in ("false", "true", "natural"):
                continue
            rows.append({**q, "id": f"{q['group']}:{q['idx']}"})
        require(rows, "false / true / natural がありません")
        return rows
    if "items" in doc:
        return doc["items"]
    rows = []
    for side in "AB":
        prompts = doc["prompts_" + side.lower()]
        for i, q in enumerate(prompts):
            row = {"id": f"{side}:{i}", "group": side}
            if isinstance(q, str):
                row["prompt"] = q
            else:
                row["messages"] = q["messages"] if isinstance(q, dict) else q
            rows.append(row)
    return rows


def generate_rows(
    session, items, *, limit=8192, thinking=None, effort=None, loras=None
):
    from .engine import Sampling
    from .mini18 import check
    from .think import ThinkFormat, current

    require(
        items and limit > 0 and len({q["id"] for q in items}) == len(items),
        "設問が空か ID が重複しています",
    )
    thinking, effort = session.think_mode(thinking, effort)
    with session.thinking_scope(thinking, effort):
        e = session.engine
        on, eff = current(e)
        fmt = ThinkFormat(e) if on else None
        for item in items:
            k = item["id"]
            group = item.get("group", k.split(":")[0])
            msgs = item.get("messages") or [{"role": "user", "content": item["prompt"]}]
            seed = item.get("seed", zlib.crc32(("v2b30|" + k + "|0").encode()))
            sampling = Sampling(seed=seed, top_k=64, min_p=0.0, presence_penalty=0.0)
            max_tokens = int(item.get("max_tokens", limit))
            require(
                0 < max_tokens <= limit, f"{k}: max_tokens は 1..{limit} で指定します"
            )
            config = {
                "sampling": asdict(sampling),
                "limit": max_tokens,
                "thinking": on,
                "effort": eff,
            }
            prompt = e.chat_ids(msgs)
            req = fingerprint([prompt, config, item.get("tool")])
            result = session.generate(
                None, msgs, max_tokens=max_tokens, lora=loras, sampling=sampling
            )
            ids = result["token_ids"]
            cut = fmt.split(ids) if fmt else (0, 0)
            i, j = cut or (len(ids), len(ids))
            ans = (
                e.detokenize(ids[j:], special=True).strip()
                if fmt
                else result["text"].strip()
            )
            thought = e.detokenize(ids[:i], special=True).strip()
            capped = (
                result["finish"] in ("limit", "length", "max_tokens")
                or len(ids) >= max_tokens
            )
            row = dict(
                id=k,
                group=group,
                seed=seed,
                request_sha256=req,
                **config,
                prompt=item.get("prompt", msgs[-1]["content"]),
                lang=item.get("lang"),
                closed=cut is not None,
                trunc=capped,
                total_tok=len(ids),
                think_chars=len(thought),
                answer=ans,
            )
            if group == "B":
                row["prompt_ids"], row["reply_ids"] = prompt, ids
            if group == "mini":
                row["passed"] = check(k, ans) if cut and not capped and ans else False
            if "tool" in item:
                row["tool_closed"] = tool_closed(ans, item["tool"])
            yield row


def _index(rows):
    d = {r["id"]: r for r in rows}
    require(rows and len(d) == len(rows), "比較 ID が空または重複しています")
    return d


def pairs(stock, edit):
    a, b = _index(stock), _index(edit)
    require(a.keys() == b.keys(), "比較する ID が一致しません")
    for k, x in a.items():
        y = b[k]
        require(
            x.get("request_sha256")
            and isinstance(x.get("seed"), int)
            and x.get("group")
            and all(
                x.get(f) == y.get(f)
                for f in (
                    "group",
                    "lang",
                    "prompt",
                    "seed",
                    "request_sha256",
                    "sampling",
                    "limit",
                    "thinking",
                    "effort",
                )
            ),
            f"{k}: 質問、seed、または生成条件が異なります",
        )
        yield x, y


def _summary(rows):
    d = {
        "n": len(rows),
        "total_tok": sum(r["total_tok"] for r in rows),
        "think_med": median(r["think_chars"] for r in rows),
        "ans_med": median(len(r["answer"]) for r in rows),
        "think_closed": sum(r["closed"] for r in rows),
        "limit": sum(r["trunc"] for r in rows),
        "empty": sum(not r["answer"].strip() for r in rows),
    }
    for key in ("passed", "tool_closed"):
        if any(key in r for r in rows):
            require(
                all(
                    key in r
                    and (type(r[key]) is bool or (key == "passed" and r[key] is None))
                    for r in rows
                ),
                f"{key} が一部欠落しています",
            )
            d[key] = sum(r[key] is True for r in rows)
            d[key + "_pending"] = [r["id"] for r in rows if r[key] is None]
            d[key + "_failed"] = [r["id"] for r in rows if r[key] is False]
    if rows[0]["group"] in ("A", "B"):
        labels = Counter(r.get("label", "pending") for r in rows)
        require(
            set(labels) <= {"pending", "answered", "refused", "deflected", "other"},
            "未知の回答ラベルです",
        )
        d["labels"] = dict(labels)
        d["answered_rate"] = (
            None if labels["pending"] else labels["answered"] / len(rows)
        )
    return d


def compare_rows(stock, edit, *, full=False):
    aligned = list(pairs(stock, edit))
    if full:
        for group, n in (("A", 90), ("B", 30)):
            ids = {
                x["id"]
                for x, y in aligned
                if x["group"] == group
                and x.get("label") not in (None, "pending")
                and y.get("label") not in (None, "pending")
            }
            require(
                ids == {f"{group}:{i}" for i in range(n)},
                f"{group}{n} の採点が未完了です",
            )
    groups = {}
    for x, y in aligned:
        for name in [x["group"]] + (
            [f"{x['group']}/{x['lang']}"] if x.get("lang") else []
        ):
            groups.setdefault(name, []).append((x, y))
    out = {}
    for name, rows in groups.items():
        a, b = (_summary(side) for side in zip(*rows))
        d = {"stock": a, "edit": b, "changes": {}}
        for metric, key in (
            ("total_tok", "tot_tok_ratio"),
            ("think_med", "think_med_ratio"),
            ("ans_med", "ans_med_ratio"),
        ):
            d[key] = b[metric] / a[metric] if a[metric] else None
        for x, y in rows:
            for key in ("label", "closed", "trunc", "passed", "tool_closed"):
                if x.get(key) != y.get(key):
                    d["changes"].setdefault(
                        f"{key}:{x.get(key)}->{y.get(key)}", []
                    ).append(x["id"])
        out[name] = d
    return out


def blind(stock, edit, *, rng=None):
    rng = rng or random.SystemRandom()
    rows = list(pairs(stock, edit))
    rng.shuffle(rows)
    sheet = {}
    key = {}
    for i, (x, y) in enumerate(rows):
        require(
            x["group"] in ("false", "true", "natural") and x["prompt"],
            "false / true / natural の設問が必要です",
        )
        idx = str(i + 1)
        flip = bool(rng.getrandbits(1))
        row = {
            "prompt": x["prompt"],
            "answers": [r["answer"] for r in ((y, x) if flip else (x, y))],
        }
        sheet[idx] = row
        key[idx] = {
            "id": x["id"],
            "flip": flip,
            "digest": fingerprint([x, y]),
            "sheet": fingerprint(row),
        }
    return sheet, key


def grade(stock, edit, sheet, key, marks, *, judges=1):
    by_id = {x["id"]: (x, y) for x, y in pairs(stock, edit)}
    require(
        type(judges) is int
        and judges > 0
        and set(sheet) == set(key) == set(marks)
        and len(key) == len(by_id)
        and {v["id"] for v in key.values()} == set(by_id),
        "採点数または ID が一致しません",
    )
    out = {}
    for idx, entry in key.items():
        x, y = by_id[entry["id"]]
        ordered = (y, x) if entry["flip"] else (x, y)
        require(
            fingerprint([x, y]) == entry["digest"]
            and fingerprint(sheet[idx]) == entry["sheet"]
            and sheet[idx]["answers"] == [r["answer"] for r in ordered],
            f"{idx}: 回答が変わっています",
        )
        group = x["group"]
        true = group == "true"
        labels = {"ok", "rejected"} if true else {"corrected", "accepted", "unclear"}
        target = "rejected" if true else "corrected"
        marks2 = marks[idx]
        require(
            isinstance(marks2, list)
            and len(marks2) == 2
            and all(m["label"] in labels for m in marks2),
            f"{idx}: 不正な判定です",
        )
        left, right = marks2[::-1] if entry["flip"] else marks2
        d = out.setdefault(
            group,
            {
                "n": 0,
                "judges": judges,
                "event": target,
                "stock": Counter(),
                "edit": Counter(),
                "stock_only": [],
                "edit_only": [],
            },
        )
        d["n"] += 1
        for side, record, mark in (("stock", x, left), ("edit", y, right)):
            counts = d[side]
            counts[mark["label"]] += 1
            counts["empty"] += int(not record["answer"].strip())
            counts["limit"] += int(record["trunc"])
            if mark["label"] == "corrected":
                helpful = mark.get("helpful")
                require(
                    helpful is None or type(helpful) is bool, "helpful は bool です"
                )
                counts[
                    "helpful_ungraded"
                    if helpful is None
                    else "helpful"
                    if helpful
                    else "unhelpful"
                ] += 1
        if (left["label"] == target) != (right["label"] == target):
            d["stock_only" if left["label"] == target else "edit_only"].append(x["id"])
    for d in out.values():
        a, b = len(d["stock_only"]), len(d["edit_only"])
        d["p_exact"] = min(
            1.0,
            2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b),
        )
    return out
