"""Repack verified NVFP4 projections into a single-file Basalt v2 checkpoint."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
from pathlib import Path

import numpy as np

from .chips_finish import require
from .gguf_fast import FastGGUF
from .inplace_bake import _sha256_file, nv_scale


def encode(buf, cols):
    """GGUF packs the first eight low and the next eight high. Basalt packs neighbors."""
    blocks = np.frombuffer(buf, np.uint8, count=len(buf) - 4).reshape(-1, 36)
    q = blocks[:, 4:].reshape(-1, 8)
    nibbles = np.concatenate((q & 15, q >> 4), axis=1)
    codes = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    tiles = blocks[:, :4].reshape(-1, 4, 32, cols // 64, 4).transpose(0, 3, 2, 1, 4)
    return codes.tobytes() + tiles.tobytes() + buf[-4:]


def reverse(buf, cols):
    """Recover the original bytes using independent offsets for the tiled block scales."""
    a = np.frombuffer(buf, np.uint8)
    rows = (len(buf) - 4) * 16 // (cols * 9)
    q = a[: rows * cols // 2].reshape(-1, 8)
    parts = np.stack([q % 16, q // 16], axis=-1).reshape(-1, 16)
    packed = (parts[:, :8] + 16 * parts[:, 8:]).reshape(-1, 32)
    row = np.arange(128)[:, None]
    group = np.arange(cols // 16)[None, :]
    indices = group // 4 * 512 + (row % 32) * 16 + row // 32 * 4 + group % 4
    scales = (
        a[rows * cols // 2 : -4]
        .reshape(rows // 128, -1)[:, indices.ravel()]
        .reshape(-1, 4)
    )
    return np.column_stack((scales, packed)).tobytes() + buf[-4:]


def _digest(f, offset, size):
    f.seek(offset)
    h = hashlib.sha256()
    while size:
        data = f.read(min(16 << 20, size))
        require(data, "Basalt のセクションが途中で切れています")
        h.update(data)
        size -= len(data)
    return h.digest()


def _sections(f):
    f.seek(0)
    magic, version, count, total = struct.unpack("<8sIIQ", f.read(24))
    require(
        magic == b"BASALTMF"
        and version == 2
        and total == f.seek(0, 2)
        and 2 <= count < 512,
        "単一ファイルの Basalt v2 に対応しています",
    )
    sections = {}
    last = 64 + count * 128
    for i in range(count):
        pos = 64 + i * 128
        f.seek(pos)
        name, offset, size, sha = struct.unpack("<64sQQ32s16x", f.read(128))
        name = name.rstrip(b"\0").decode()
        require(
            name not in sections and offset + size <= total and size > 0,
            "Basalt のセクションが不正です",
        )
        sections[name] = (offset, size, pos, sha)
    for offset, size, _, sha in sorted(sections.values()):
        require(
            last <= offset and sha == _digest(f, offset, size),
            "Basalt のセクション重複または SHA-256 不一致",
        )
        last = offset + size
    require(
        "gguf" in sections
        and "meta" in sections
        and sum(sections["meta"][:2]) == total,
        "gguf または末尾の meta がありません",
    )
    return sections


def _weight(ts, k, cols, rows):
    t = ts.get(k)
    require(
        t
        and t.tensor_type.name == "NVFP4"
        and list(t.shape[:2]) == [cols, rows]
        and all(i == 1 for i in t.shape[2:])
        and t.n_bytes == rows * cols * 9 // 16,
        f"{k}: 元 GGUF の型または形状が異なります",
    )
    return t.data.tobytes() + struct.pack("<f", nv_scale(ts, k))


def repack(src, stock, edit, lora, out, name):
    src, out = Path(src), Path(out)
    keys = {
        t.name.removesuffix(".lora_a")
        for t in FastGGUF(lora).tensors
        if t.name.endswith(".lora_a")
    }
    require(
        name
        and keys
        and all(
            re.fullmatch(r"blk\.\d+\.(attn_output|ffn_down)\.weight", k) for k in keys
        ),
        "Basalt の対象は attn_output / ffn_down のみです",
    )
    base, candidate = ({t.name: t for t in FastGGUF(p).tensors} for p in (stock, edit))
    with src.open("rb") as f:
        sections = _sections(f)
        go, gs, gp, _ = sections["gguf"]
        mo, ms, mp, _ = sections["meta"]
        f.seek(mo)
        meta = json.loads(f.read(ms))
        ts = meta["tensors"]
        end = 0
        for t in sorted(ts.values(), key=lambda t: t["offset"]):
            end0 = t["offset"] + t["bytes"]
            require(
                end <= t["offset"] and t["bytes"] > 0 and end0 <= gs,
                "Basalt テンソル範囲が不正です",
            )
            end = end0
        plan = {}
        for k in sorted(keys):
            t = ts.get(k, {})
            scale = ts.get(k.removesuffix("weight") + "scale", {})
            require(
                t.get("type_id") == 45
                and scale.get("type") == "F32"
                and scale.get("bytes") == 4
                and scale["offset"] == t["offset"] + t["bytes"],
                f"{k}: NVFP4_PLANES と F32 scale が必要です",
            )
            cols, rows = t["shape"]
            require(
                cols > 0
                and rows > 0
                and cols % 64 == 0
                and rows % 128 == 0
                and t["bytes"] == rows * cols * 9 // 16,
                f"{k}: タイル形状が不正です",
            )
            off = go + t["offset"]
            f.seek(off)
            require(
                f.read(t["bytes"] + 4) == encode(_weight(base, k, cols, rows), cols),
                f"{k}: 元の重みまたは scale が一致しません",
            )
            plan[k] = (off, cols, rows)
        meta["name"] = name
        meta.setdefault("gguf_kv", {})["general.name"] = name
        meta.setdefault("checkpoint", {})["bits"] = (
            "Modified NVFP4 projections and FP32 weight scales. Other sections use the original pack."
        )
        meta["modification"] = {
            "method": "lossless NVFP4 repack",
            "matrices": sorted(keys),
            "base_pack_sha256": _sha256_file(src),
            "source_gguf_sha256": [_sha256_file(p) for p in FastGGUF(edit).parts],
        }
        payload = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
        out.parent.mkdir(parents=True, exist_ok=True)
        f.seek(0)
        with out.open("xb+") as g:
            try:
                shutil.copyfileobj(f, g, 16 << 20)
                for k, (off, cols, rows) in plan.items():
                    buf = _weight(candidate, k, cols, rows)
                    g.seek(off)
                    g.write(encode(buf, cols))
                    g.seek(off)
                    require(
                        reverse(g.read(len(buf)), cols) == buf, f"{k}: 逆変換不一致"
                    )
                digest = _digest(g, go, gs)
                g.seek(mo)
                g.write(payload)
                g.truncate()
                g.seek(16)
                g.write(struct.pack("<Q", mo + len(payload)))
                g.seek(gp + 80)
                g.write(digest)
                g.seek(mp + 72)
                g.write(
                    struct.pack("<Q32s", len(payload), hashlib.sha256(payload).digest())
                )
                verified = _sections(g)
                require(verified.keys() == sections.keys(), "Basalt セクションの不一致")
            except BaseException:
                g.close()
                out.unlink(missing_ok=True)
                raise
    return {
        "path": str(out),
        "sha256": _sha256_file(out),
        "matrices": len(plan),
        "sections": len(verified),
        "inference_tested": False,
    }
