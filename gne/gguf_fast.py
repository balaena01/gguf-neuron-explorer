"""GGUF の軽い読み手(メタデータとテンソル情報だけ)。

gguf-py の GGUFReader は語彙(15〜25 万語)とマージ表を 1 要素ずつ numpy のビューに組み立てるので、
読むだけで数秒かかる(Qwen3.5-4B で約 6 秒)。本ツールが毎回要るのはスカラーのメタデータ、チャットテンプレート、
語彙数、テンソルの名前・型・形状・位置だけなので、配列は長さだけ数えて読み飛ばす。
テンソルのデータは GGUFReader と同じ形の numpy 配列(np.memmap のビュー、量子化型は uint8 のバイト列)で返す。
全フィールドを写す bake では GGUFReader を使う(weights.Weights.reader)。
"""

from __future__ import annotations

import struct
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFValueType

from .quant import block_sizes, byte_shape, qtype_of

_SCALAR = {
    GGUFValueType.UINT8: "<B", GGUFValueType.INT8: "<b", GGUFValueType.UINT16: "<H", GGUFValueType.INT16: "<h",
    GGUFValueType.UINT32: "<I", GGUFValueType.INT32: "<i", GGUFValueType.FLOAT32: "<f", GGUFValueType.BOOL: "<?",
    GGUFValueType.UINT64: "<Q", GGUFValueType.INT64: "<q", GGUFValueType.FLOAT64: "<d",
}
_NP = {
    GGUFValueType.UINT8: np.uint8, GGUFValueType.INT8: np.int8, GGUFValueType.UINT16: np.uint16,
    GGUFValueType.INT16: np.int16, GGUFValueType.UINT32: np.uint32, GGUFValueType.INT32: np.int32,
    GGUFValueType.FLOAT32: np.float32, GGUFValueType.BOOL: np.bool_, GGUFValueType.UINT64: np.uint64,
    GGUFValueType.INT64: np.int64, GGUFValueType.FLOAT64: np.float64,
}
_TENSOR_NP = {
    GGMLQuantizationType.F16: np.float16, GGMLQuantizationType.F32: np.float32, GGMLQuantizationType.F64: np.float64,
    GGMLQuantizationType.I8: np.int8, GGMLQuantizationType.I16: np.int16, GGMLQuantizationType.I32: np.int32,
    GGMLQuantizationType.I64: np.int64,
}
_SMALL_ARRAY = 4096          # これ以下の数値配列は値も読む(層ごとの feed_forward_length など)


@dataclass
class FastTensor:
    name: str
    tensor_type: GGMLQuantizationType
    shape: list[int]          # ggml の ne(GGUFReader の ReaderTensor.shape と同じ並び)
    n_elements: int
    n_bytes: int
    data_offset: int
    _mm: np.memmap
    hdmd: object = None       # prism.hadamard で入力の軸を回して保存した重み(hadamard.Hadamard。tensor_to_f32 が元の向きに戻す)

    @property
    def data(self) -> np.ndarray:
        dims = list(self.shape)
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()
        np_dims = tuple(reversed(dims))
        dt = _TENSOR_NP.get(self.tensor_type)
        if dt is None:
            raw = self._mm[self.data_offset:self.data_offset + self.n_bytes]
            return raw.reshape(byte_shape(np_dims, self.tensor_type))
        return self._mm[self.data_offset:self.data_offset + self.n_bytes].view(dt).reshape(np_dims)


_SPLIT_RE = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")


def split_paths(path: str | Path) -> list[Path] | None:
    """分割 GGUF(NAME-00001-of-00003.gguf)のファイルを番号順に。分割でなければ None。どのファイルを渡してもよい。"""
    p = Path(path)
    m = _SPLIT_RE.match(p.name)
    if not m:
        return None
    n = int(m["count"])
    return [p.with_name(f"{m['stem']}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def first_shard(path: str | Path) -> Path:
    """llama.cpp は 1 番目のファイルから読む。分割でなければそのまま。"""
    parts = split_paths(path)
    return parts[0] if parts else Path(path)


class FastGGUF:
    """1 ファイルの GGUF。分割 GGUF は 1 番目のファイルのメタデータに、全ファイルのテンソルを合わせて 1 つに見せる。"""

    def __init__(self, path: str | Path, *, _part: bool = False):
        path = Path(path)
        parts = None if _part else split_paths(path)
        if parts:
            missing = [p.name for p in parts if not p.exists()]
            if missing:
                raise ValueError(f"分割 GGUF のファイルが足りません: {', '.join(missing)}")
            path = parts[0]
        self.path = path
        self.parts = parts or [path]
        self.n_bytes = sum(p.stat().st_size for p in self.parts)
        self._mm = np.memmap(self.path, mode="r")
        buf = memoryview(self._mm)
        if bytes(buf[:4]) != b"GGUF":
            raise ValueError(f"{self.path}: GGUF ではありません")
        version, = struct.unpack_from("<I", buf, 4)
        if version not in (2, 3):
            raise ValueError(f"{self.path}: 未対応の GGUF バージョン {version}(ビッグエンディアンの可能性)")
        n_tensors, n_kv = struct.unpack_from("<QQ", buf, 8)
        self.values: dict[str, object] = {}
        self.types: dict[str, tuple[GGUFValueType, GGUFValueType | None]] = {}
        self.array_len: dict[str, int] = {}
        off = 24
        for _ in range(n_kv):
            key, off = self._str(buf, off)
            vtype = GGUFValueType(struct.unpack_from("<I", buf, off)[0])
            off += 4
            if vtype == GGUFValueType.ARRAY:
                etype = GGUFValueType(struct.unpack_from("<I", buf, off)[0])
                count, = struct.unpack_from("<Q", buf, off + 4)
                off += 12
                self.types[key] = (vtype, etype)
                self.array_len[key] = count
                full = key.startswith("prism.hadamard.")      # Hadamard で畳んだ重みの名前と符号は全部読む(hadamard.py)
                if etype == GGUFValueType.STRING:
                    if full:
                        vals = []
                        for _ in range(count):
                            v, off = self._str(buf, off)
                            vals.append(v)
                        self.values[key] = vals
                    else:
                        off = self._skip_strings(buf, off, count)
                elif etype == GGUFValueType.ARRAY:
                    raise ValueError(f"{key}: 入れ子の配列には対応していません")
                else:
                    size = np.dtype(_NP[etype]).itemsize * count
                    if count <= _SMALL_ARRAY or full:
                        self.values[key] = np.frombuffer(buf, dtype=_NP[etype], count=count, offset=off).tolist()
                    off += size
            else:
                self.types[key] = (vtype, None)
                if vtype == GGUFValueType.STRING:
                    self.values[key], off = self._str(buf, off)
                else:
                    fmt = _SCALAR[vtype]
                    self.values[key], = struct.unpack_from(fmt, buf, off)
                    off += struct.calcsize(fmt)
        kv_end = off                             # ここからテンソルの一覧(書き直すときにメタデータのバイト列をそのまま写す)
        infos = []
        for _ in range(n_tensors):
            name, off = self._str(buf, off)
            n_dims, = struct.unpack_from("<I", buf, off)
            dims = list(struct.unpack_from(f"<{n_dims}Q", buf, off + 4))
            off += 4 + 8 * n_dims
            ttype, toff = struct.unpack_from("<IQ", buf, off)
            off += 12
            infos.append((name, dims, qtype_of(ttype), toff))
        align = int(self.values.get("general.alignment", 32))
        self.alignment, self.kv_end = align, kv_end
        start = off + (-off % align)
        self.tensors: list[FastTensor] = []
        for name, dims, ttype, toff in infos:
            n_el = int(np.prod(dims)) if dims else 1
            bs, ts = block_sizes(ttype)
            self.tensors.append(FastTensor(name, ttype, dims, n_el, n_el * ts // bs, start + toff, self._mm))
        for p in self.parts[1:]:                # 分割の残りはテンソルだけ受け取る(メタデータは 1 番目のもの)
            self.tensors += FastGGUF(p, _part=True).tensors
        want = self.values.get("split.tensors.count")
        if len(self.parts) > 1 and want is not None and int(want) != len(self.tensors):
            raise ValueError(f"{self.path.name}: テンソルが {len(self.tensors)} 個しかありません(split.tensors.count = {want})")

    @property
    def is_split(self) -> bool:
        return len(self.parts) > 1

    @staticmethod
    def _str(buf, off: int) -> tuple[str, int]:
        n, = struct.unpack_from("<Q", buf, off)
        return bytes(buf[off + 8:off + 8 + n]).decode("utf-8", "replace"), off + 8 + n

    @staticmethod
    def _skip_strings(buf, off: int, count: int) -> int:
        unpack = struct.Struct("<Q").unpack_from
        for _ in range(count):
            off += 8 + unpack(buf, off)[0]
        return off

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _is_bytes(raw) -> bool:
    return isinstance(raw, (bytes, bytearray, memoryview))


_COPY_CHUNK = 64 << 20


def _copy_range(fsrc, fdst, offset: int, n: int) -> None:
    """fsrc の offset から n バイトを fdst に写す(64 MiB ずつ読む)。"""
    fsrc.seek(offset)
    left = int(n)
    while left > 0:
        b = fsrc.read(min(_COPY_CHUNK, left))
        if not b:
            raise ValueError(f"元のファイルが途中で終わりました(あと {left} バイト)")
        fdst.write(b)
        left -= len(b)


def rewrite_gguf(src: str | Path, dst: str | Path, replace: dict[str, tuple[GGMLQuantizationType, object]],
                 extra_kv: dict[str, str] | None = None) -> None:
    """1 つの GGUF ファイル(分割の 1 つでもよい)を、指定したテンソルだけ型とバイト列を差し替えて書き直す。メタデータの
    バイト列はそのまま写す(分割の 2 番目以降は split.* だけを持つので、gguf-py の書き出しだと余計なキーが入る)。
    差し替えはバイト列か、書くときに作るもの(nbytes と tofile(f) を持つ。専門家の 3 次元テンソルをスラブごとに書く
    gain._SlabStream。テンソル全体をメモリに持たない)。extra_kv(文字列の値)はメタデータの最後に足す(gne.patches など。
    元のファイルに同じキーがあれば断る)。"""
    g = FastGGUF(src, _part=True)
    extra_kv = dict(extra_kv or {})
    dup = sorted(k for k in extra_kv if k in g.types)
    if dup:
        raise ValueError(f"{Path(src).name} にはすでに {', '.join(dup)} があります")
    buf = memoryview(g._mm)
    align = g.alignment
    plan, off = [], 0
    for t in g.tensors:
        q, raw = replace.get(t.name, (t.tensor_type, None))
        size = t.n_bytes if raw is None else len(raw) if _is_bytes(raw) else int(raw.nbytes)
        off += -off % align
        plan.append((t, q, raw, off))
        off += size
    missing = set(replace) - {t.name for t in g.tensors}
    if missing:
        raise ValueError(f"{Path(src).name} に無いテンソル: {sorted(missing)[:3]}")
    with open(dst, "wb") as f, open(src, "rb") as src_fd:
        head = bytearray(buf[:g.kv_end])
        if extra_kv:                              # キーの数を増やし、文字列のキーと値を最後に足す
            n_tensors, n_kv = struct.unpack_from("<QQ", head, 8)
            struct.pack_into("<QQ", head, 8, n_tensors, n_kv + len(extra_kv))
            for k, v in extra_kv.items():
                kb, vb = k.encode("utf-8"), str(v).encode("utf-8")
                head += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", int(GGUFValueType.STRING)) + struct.pack("<Q", len(vb)) + vb
        f.write(bytes(head))
        for t, q, _, toff in plan:
            name = t.name.encode("utf-8")
            f.write(struct.pack("<Q", len(name)) + name + struct.pack("<I", len(t.shape)))
            f.write(struct.pack(f"<{len(t.shape)}Q", *t.shape) + struct.pack("<IQ", int(getattr(q, "value", q)), toff))
        f.write(b"\0" * (-f.tell() % align))
        base = f.tell()
        for t, _, raw, toff in plan:
            f.write(b"\0" * (base + toff - f.tell()))
            if raw is None:                       # 写すだけのテンソルはファイルから少しずつ読んで書く(memmap の頁をプロセスに
                _copy_range(src_fd, f, t.data_offset, t.n_bytes)   # 抱えないので、大きなファイルでも常駐の大きさが増えない)
            elif _is_bytes(raw):
                f.write(raw)
            else:
                start = f.tell()
                raw.tofile(f)
                if f.tell() - start != int(raw.nbytes):
                    raise ValueError(f"{t.name}: 書いた大きさ {f.tell() - start} が {int(raw.nbytes)} と違います")
