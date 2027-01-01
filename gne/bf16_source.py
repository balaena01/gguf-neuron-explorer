"""BF16 Route B. Read local shards or cache byte ranges of a single immutable GGUF."""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import replace
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from .gguf_fast import FastGGUF
from .steer import GneError


def _range(url, start, size, identity=None):
    headers = {
        "Range": f"bytes={start}-{start + size - 1}",
        "Accept-Encoding": "identity",
    }
    with urlopen(Request(url, headers=headers), timeout=120) as res:
        tag = res.headers.get("ETag")
        cr = res.headers.get("Content-Range", "")
        total = cr.rpartition("/")[2]
        if not (
            res.status == 206 and tag and not tag.startswith("W/") and total.isdigit()
        ):
            raise GneError("BAD_ARGS", "BF16 取得には Range と固定 ETag が必要です")
        current = (tag, int(total))
        if identity is not None and current != identity:
            raise GneError("BAD_ARGS", "取得中に BF16 ファイルが変更されました")
        n = min(size, int(total) - start)
        if n <= 0 or cr != f"bytes {start}-{start + n - 1}/{total}":
            raise GneError("BAD_ARGS", "Content-Range が一致しません")
        raw = res.read(n + 1)
        if len(raw) != n:
            raise GneError("BAD_ARGS", "BF16 の取得サイズが一致しません")
    return raw, current


def _cache(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("xb") as f:
        f.write(data)
    tmp.replace(path)


def _remote(url, root):
    if not root:
        raise GneError("BAD_ARGS", "BF16 URL には --bf16-cache が必要です")
    size = 8 << 20
    raw, identity = _range(url, 0, size)
    key = hashlib.sha256(repr((url, identity)).encode()).hexdigest()
    folder = Path(root) / key
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        header = folder / f"header-{size}.gguf"
        _cache(header, raw)
        try:
            gg = FastGGUF(header)
            break
        except struct.error as exc:
            if size >= 128 << 20 or len(raw) == identity[1]:
                raise GneError(
                    "BAD_ARGS", "BF16 GGUF ヘッダが不正か大きすぎます"
                ) from exc
            size *= 2
            raw, _ = _range(url, 0, size, identity)
    if int(gg.values.get("split.count", 1)) != 1:
        raise GneError("BAD_ARGS", "分割 BF16 はローカルファイルを指定してください")

    def fetch(t):
        start, n = t.data_offset, t.n_bytes
        path = folder / f"{start}-{n}.bin"
        checksum = path.with_suffix(".sha256")
        if start + n > identity[1]:
            raise GneError("BAD_ARGS", f"{t.name}: BF16 が短すぎます")
        if (
            not path.is_file()
            or not checksum.is_file()
            or path.stat().st_size != n
            or hashlib.sha256(np.memmap(path, mode="r")).hexdigest()
            != checksum.read_text()
        ):
            raw, _ = _range(url, start, n, identity)
            _cache(path, raw)
            _cache(checksum, hashlib.sha256(raw).hexdigest().encode())
        return replace(t, data_offset=0, _mm=np.memmap(path, mode="r"))

    return gg, fetch


def reference_tensors(src, targets, cache, arch):
    if str(src).startswith("https://"):
        gg, fetch = _remote(str(src), cache)
    else:
        gg = FastGGUF(src)

        def fetch(t):
            return t

    if gg.values.get("general.architecture") != arch:
        raise GneError("BAD_ARGS", "BF16 と対象 GGUF のアーキテクチャが異なります")
    ts = {t.name: t for t in gg.tensors}
    result = {}
    for name in targets:
        t = ts.get(name)
        if t is None or t.tensor_type.name != "BF16" or t.hdmd is not None:
            raise GneError("BAD_ARGS", f"{name}: 対応する元の BF16 重みが必要です")
        result[name] = fetch(t)
    return result
