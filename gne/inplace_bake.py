"""複数 LoRA の 1 パス統合と exact same-size (`delta = +0`) in-place GGUF 焼き込み。

Muse-Glimmer-1.5-30B の全 16 量子化展開で検証した仕組みを汎用化:
- 複数の LoRA (`PATH[:SCALE]`) を `merge_tensors` で 1 パス統合してから適用 (2 段編集の誤差蓄積を防ぐ)。
- 対象テンソルのみ元と同じ量子化型・同じバイト長で in-place 上書き (メタデータ・他テンソルはビット完全一致、サイズ差 +0)。
- NVFP4 の伴走 F32 `.scale` テンソルを自動検出し、`W_true = dequant(W) * old_scale` でスケール連動焼き込み。
- Unsloth / llama.cpp の `imatrix` GGUF を渡せば IQ2 / IQ3 / K-quant も高維持率で同サイズ再量子化。
- `edit_kept` が下限 (`min_kept_abort`) を下回ったら出力を消して中断し、破損ファイルの生成を防ぐ。
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .gguf_fast import FastGGUF, _SPLIT_RE, split_paths
from .headproj import load_lora_tensors, merge_tensors
from .quant import dequantize, load_imatrix, quantize
from .steer import GneError

NVFP4_MAX_ABS = 2688.0          # NVFP4 (FP4 E2M1 x E4M3 block scale) の量子化上限の目安
NVFP4_HEADROOM = 0.99


def parse_lora_specs(specs: list[str | tuple[str | Path, float]]) -> list[tuple[Path, float]]:
    """["a.lora.gguf:5.0", "b.lora.gguf:1.0"] または [(path, scale), ...] → [(Path, float), ...]。"""
    out: list[tuple[Path, float]] = []
    for item in specs:
        if isinstance(item, tuple):
            p, sc = Path(item[0]), float(item[1])
        else:
            s = str(item)
            head, sep, tail = s.rpartition(":")
            if sep and head and not Path(s).exists():
                try:
                    p, sc = Path(head), float(tail)
                except ValueError:
                    p, sc = Path(s), 1.0
            else:
                p, sc = Path(s), 1.0
        if not p.is_file():
            raise GneError("FILE_NOT_FOUND", f"LoRA ファイルがありません: {p}")
        if not np.isfinite(sc) or sc == 0.0:
            raise GneError("BAD_ARGS", f"LoRA の倍率は 0 でない有限の数です ({sc!r})")
        out.append((p, sc))
    if not out:
        raise GneError("BAD_ARGS", "焼き込む LoRA を 1 つ以上指定してください")
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def bake_lora_inplace(
    src_gguf: str | Path,
    loras: list[str | tuple[str | Path, float]],
    dst_gguf: str | Path | None = None,
    *,
    imatrix_path: str | Path | None = None,
    in_place: bool = False,
    min_kept_abort: float = 0.35,
    compute_sha256: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """1 本以上の LoRA を GGUF へ exact same-size (`delta = +0`) で焼き込む。

    - `in_place=False` (既定): `src_gguf` を `dst_gguf` へコピーし、`dst_gguf` 側だけを上書きする。
    - `in_place=True`: `src_gguf` を直接上書きする (`dst_gguf` は省略可)。
    - Companion `.scale` (F32, NVFP4 用) があれば自動でスケール連動再量子化を行う。
    - `imatrix_path` があれば各対象テンソルの重要度ベクトルを使って再量子化する。
    """
    t0 = time.perf_counter()
    src = Path(src_gguf)
    src_parts = split_paths(src) or [src]
    missing_src = [p for p in src_parts if not p.is_file()]
    if missing_src:
        raise GneError("FILE_NOT_FOUND", f"元 GGUF がありません: {missing_src[0]}")
    is_split = len(src_parts) > 1
    entries = parse_lora_specs(loras)

    if in_place:
        dst_parts = list(src_parts)
    else:
        if dst_gguf is None:
            raise GneError("BAD_ARGS", "出力パス (dst_gguf) を指定してください (直接書き換える場合のみ in_place=True)")
        dst = Path(dst_gguf)
        if is_split:
            m = _SPLIT_RE.match(dst.name)
            stem = m["stem"] if m else re.sub(r"\.gguf$", "", dst.name)
            dst_parts = [dst.parent / f"{stem}-{k + 1:05d}-of-{len(src_parts):05d}.gguf" for k in range(len(src_parts))]
        else:
            dst_parts = [dst]
        if {p.resolve() for p in dst_parts} & {p.resolve() for p in src_parts}:
            raise GneError("BAD_ARGS", "出力パスが元ファイルと同じです (直接書き換えるなら in_place=True を明示してください)")

    merged = merge_tensors(*[load_lora_tensors(p, sc) for p, sc in entries])
    if not merged:
        raise GneError("BAD_ARGS", "LoRA に適用できるテンソルがありません")

    im_map: dict[str, np.ndarray] = load_imatrix(imatrix_path) if imatrix_path not in (None, "") else {}
    orig_sizes = [p.stat().st_size for p in src_parts]
    orig_total = sum(orig_sizes)

    created_dsts: list[Path] = []
    if not in_place:
        dst_parts[0].parent.mkdir(parents=True, exist_ok=True)
        try:
            for sp, dp in zip(src_parts, dst_parts, strict=True):
                shutil.copyfile(sp, dp)
                created_dsts.append(dp)
        except Exception:
            for dp in created_dsts:
                dp.unlink(missing_ok=True)
            raise

    try:
        fg = FastGGUF(dst_parts[0])
        shard_idx = {Path(p).resolve(): k for k, p in enumerate(fg.parts)}
        tmap = {t.name: t for t in fg.tensors}
        total_tensors = len(tmap)
        missing = [nm for nm in merged if nm not in tmap]
        if missing:
            raise GneError("BAD_ARGS", f"対象テンソルが GGUF に見つかりません: {', '.join(missing[:5])}")

        patches_by_shard: dict[int, list[tuple[int, bytes]]] = {}
        tensor_stats: list[dict] = []
        qtypes_seen: set[str] = set()
        items = sorted(merged.items())

        for idx, (name, (A, B)) in enumerate(items, 1):
            t = tmap[name]
            k = shard_idx[Path(t._mm.filename).resolve()]
            q = t.tensor_type
            qtypes_seen.add(q.name)
            rank = int(A.shape[-2])
            dW = (B.astype(np.float32) @ A.astype(np.float32)).astype(np.float32)

            scale_name = f"{name[:-7]}.scale" if name.endswith(".weight") else ""
            scale_t = tmap.get(scale_name)

            raw_data = t.data
            W_raw = (raw_data.astype(np.float32) if raw_data.dtype != np.uint8 else dequantize(raw_data, q))
            if W_raw.shape != dW.shape:
                raise GneError("BAD_ARGS", f"{name}: 重み形状 {W_raw.shape} と LoRA dW 形状 {dW.shape} が一致しません")

            im = im_map.get(name)
            scale_updated = False
            if scale_t is not None:
                old_scale = float(np.asarray(scale_t.data, dtype=np.float32).reshape(-1)[0])
                W_orig_ref = W_raw * old_scale
                W_target_ref = W_orig_ref + dW
                peak = float(np.max(np.abs(W_target_ref)))
                new_scale = max(old_scale, peak / (NVFP4_MAX_ABS * NVFP4_HEADROOM))
                W_store_target = W_target_ref / new_scale
                new_bytes = quantize(W_store_target, q, imatrix=im)
                if len(new_bytes) != t.n_bytes:
                    raise GneError("INTERNAL", f"{name}: 量子化サイズ {len(new_bytes)} != 元サイズ {t.n_bytes}")
                W_chk = _dequant_bytes(new_bytes, q, raw_data.shape, raw_data.dtype) * new_scale
                patches_by_shard.setdefault(k, []).append((t.data_offset, new_bytes))
                if new_scale != old_scale:
                    sc_bytes = np.array([new_scale], dtype=np.float32).tobytes()
                    if len(sc_bytes) != scale_t.n_bytes:
                        raise GneError("INTERNAL", f"{scale_name}: scale サイズ不一致")
                    sk = shard_idx[Path(scale_t._mm.filename).resolve()]
                    patches_by_shard.setdefault(sk, []).append((scale_t.data_offset, sc_bytes))
                    scale_updated = True
            else:
                W_orig_ref = W_raw
                W_target_ref = W_raw + dW
                new_bytes = quantize(W_target_ref, q, imatrix=im)
                if len(new_bytes) != t.n_bytes:
                    raise GneError("INTERNAL", f"{name}: 量子化サイズ {len(new_bytes)} != 元サイズ {t.n_bytes}")
                W_chk = _dequant_bytes(new_bytes, q, raw_data.shape, raw_data.dtype)
                patches_by_shard.setdefault(k, []).append((t.data_offset, new_bytes))

            diff = W_chk - W_orig_ref
            dw_sq = float(np.sum(dW * dW))
            kept = float(np.sum(diff * dW) / (dw_sq + 1e-12))
            err = float(np.linalg.norm(W_chk - W_target_ref) / (np.sqrt(dw_sq) + 1e-12))
            if not (np.isfinite(kept) and np.isfinite(err)):
                raise GneError("INTERNAL", f"{name}: 再量子化後に NaN/Inf が発生しました")
            stat = {
                "tensor": name,
                "qtype": q.name,
                "rank": rank,
                "edit_kept": round(kept, 5),
                "requant_err": round(err, 5),
                "used_imatrix": im is not None,
                "has_scale": scale_t is not None,
                "scale_updated": scale_updated,
            }
            if is_split:
                stat["shard"] = dst_parts[k].name
            tensor_stats.append(stat)
            if progress:
                progress(idx, len(items), f"bake {name}")

        min_k = min(s["edit_kept"] for s in tensor_stats)
        med_k = float(np.median([s["edit_kept"] for s in tensor_stats]))
        max_k = max(s["edit_kept"] for s in tensor_stats)
        max_e = max(s["requant_err"] for s in tensor_stats)

        t = scale_t = raw_data = None
        if min_k < float(min_kept_abort):
            del fg, tmap
            raise GneError(
                "BAKE_LOW_KEEP",
                f"編集維持率が下限未満です (min_kept={min_k:.4f} < {min_kept_abort:.4f})。量子化が粗すぎるか .scale/imatrix が不足しています。",
            )

        del fg, tmap
        for k, shard_patches in sorted(patches_by_shard.items()):
            with open(dst_parts[k], "r+b") as f:
                for off, data in shard_patches:
                    f.seek(off)
                    f.write(data)
                f.flush()
                os.fsync(f.fileno())

        new_sizes = [p.stat().st_size for p in dst_parts]
        for dp, ns, osz in zip(dst_parts, new_sizes, orig_sizes, strict=True):
            if ns != osz:
                raise GneError("INTERNAL", f"ファイルサイズが変化しました ({dp.name}: {ns} != {osz})")
        new_total = sum(new_sizes)

        shas = [_sha256_file(p) for p in dst_parts] if compute_sha256 else None
        out = {
            "src": str(src_parts[0]),
            "dst": str(dst_parts[0]),
            "bytes": new_total,
            "delta_bytes": new_total - orig_total,
            "total_tensors": total_tensors,
            "edited_tensors": len(tensor_stats),
            "qtypes": sorted(qtypes_seen),
            "min_kept": round(min_k, 5),
            "med_kept": round(med_k, 5),
            "max_kept": round(max_k, 5),
            "max_err": round(max_e, 5),
            "imatrix": str(imatrix_path) if imatrix_path else None,
            "sha256": shas[0] if shas else None,
            "loras": [{"path": str(p), "scale": sc} for p, sc in entries],
            "tensors": tensor_stats,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        if is_split:
            out.update({
                "is_split": True,
                "parts": [str(p) for p in dst_parts],
                "part_bytes": new_sizes,
                "part_delta_bytes": [ns - osz for ns, osz in zip(new_sizes, orig_sizes, strict=True)],
                "edited_shards": [dst_parts[k].name for k in sorted(patches_by_shard)],
                "sha256_parts": ({p.name: h for p, h in zip(dst_parts, shas, strict=True)} if shas else None),
            })
        return out
    except Exception:
        for dp in created_dsts:
            dp.unlink(missing_ok=True)
        raise


def _dequant_bytes(raw: bytes, q, shape: tuple[int, ...], orig_dtype: np.dtype) -> np.ndarray:
    if orig_dtype != np.uint8:
        return np.frombuffer(raw, dtype=orig_dtype).reshape(shape).astype(np.float32)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    return dequantize(arr, q)
