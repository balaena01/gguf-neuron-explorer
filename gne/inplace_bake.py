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
import subprocess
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
# in-place 再量子化で編集維持率崩壊・破損リスクが高い超低ビット型 (1〜1.5 bit 系)
UNSAFE_INPLACE_QTYPES = frozenset({"IQ1_S", "IQ1_M", "TQ1_0", "TQ2_0", "Q1_0"})
HIGH_PRECISION_QTYPES = frozenset({"BF16", "F16", "F32"})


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
    allow_unsafe_qtypes: bool = False,
    compute_sha256: bool = True,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """1 本以上の LoRA を GGUF へ exact same-size (`delta = +0`) で焼き込む。

    - `in_place=False` (既定): `src_gguf` を `dst_gguf` へコピーし、`dst_gguf` 側だけを上書きする。
    - `in_place=True`: `src_gguf` を直接上書きする (`dst_gguf` は省略可)。
    - Companion `.scale` (F32, NVFP4 用) があれば自動でスケール連動再量子化を行う。
    - `imatrix_path` があれば各対象テンソルの重要度ベクトルを使って再量子化する。
    - `IQ1_S` / `IQ1_M` / `TQ1_0` / `TQ2_0` / `Q1_0` 等の超低ビット対象テンソルは既定でコピー前に中断する
      (`allow_unsafe_qtypes=False`)。BF16 元モデルに焼き込んでから `bake_and_quantize_singleshot` を使うことを推奨。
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

    # コピー前の高速事前検査: 対象テンソル存在・超低ビット型 (IQ1_S 等) の保護
    fg_pre = FastGGUF(src_parts[0])
    tmap_pre = {t.name: t for t in fg_pre.tensors}
    missing_pre = [nm for nm in merged if nm not in tmap_pre]
    if missing_pre:
        del fg_pre, tmap_pre
        raise GneError("BAD_ARGS", f"対象テンソルが GGUF に見つかりません: {', '.join(missing_pre[:5])}")
    if not allow_unsafe_qtypes:
        unsafe = [(nm, tmap_pre[nm].tensor_type.name) for nm in sorted(merged)
                  if tmap_pre[nm].tensor_type.name in UNSAFE_INPLACE_QTYPES]
        if unsafe:
            sample = ", ".join(f"{nm}({qt})" for nm, qt in unsafe[:4])
            del fg_pre, tmap_pre
            raise GneError(
                "BAKE_UNSAFE_QTYPE",
                f"対象テンソルに超低ビット量子化型が含まれるため in-place 焼き込みを中断しました ({len(unsafe)} 件: {sample})",
                "BF16/F16 モデルに焼き込んでから llama-quantize で一発量子化 (bake_and_quantize_singleshot / chips-v2 bake-quants) してください。"
                "強制実行時のみ allow_unsafe_qtypes=True (--allow-unsafe-qtypes) を指定します。",
            )
    del fg_pre, tmap_pre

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


def _check_high_precision_targets(src_gguf: Path, loras: list[tuple[Path, float]]) -> None:
    """single-shot 焼き込み元が BF16 / F16 / F32 であることを事前確認する。"""
    merged = merge_tensors(*[load_lora_tensors(p, sc) for p, sc in loras])
    if not merged:
        raise GneError("BAD_ARGS", "LoRA に適用できるテンソルがありません")
    fg = FastGGUF(src_gguf)
    tmap = {t.name: t for t in fg.tensors}
    bad = []
    for nm in sorted(merged):
        t = tmap.get(nm)
        if t is None:
            del fg, tmap
            raise GneError("BAD_ARGS", f"対象テンソルが元 GGUF に見つかりません: {nm}")
        if t.tensor_type.name not in HIGH_PRECISION_QTYPES:
            bad.append(f"{nm}({t.tensor_type.name})")
    del fg, tmap
    if bad:
        raise GneError(
            "BAD_ARGS",
            f"single-shot 焼き込み元は BF16/F16/F32 が必要です (量子化済みテンソル検出: {', '.join(bad[:4])})",
            "BF16 または F16 の元 GGUF を指定してください (量子化済みへの直接焼き込みは bake_lora_inplace を使用)",
        )


def bake_and_quantize_singleshot(
    src_bf16_gguf: str | Path,
    loras: list[str | tuple[str | Path, float]],
    out_dir: str | Path,
    quants: list[str],
    *,
    stem: str | None = None,
    baked_bf16_path: str | Path | None = None,
    imatrix_path: str | Path | None = None,
    quantize_bin: str | Path | None = None,
    threads: int | None = None,
    min_kept_abort: float = 0.95,
    compute_sha256: bool = True,
    keep_bf16: bool = True,
    extra_args: list[str] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """BF16/F16 元モデルに `W + dW` を高精度 (kept ≈ 1.0, delta=+0) で焼き込み、そこから各量子化型へ一発量子化する。

    二重量子化誤差と IQ1_S 等の in-place 再量子化劣化を完全に回避するリリース用パイプライン。
    """
    t0 = time.perf_counter()
    src = Path(src_bf16_gguf)
    if not src.is_file():
        raise GneError("FILE_NOT_FOUND", f"元 BF16/F16 GGUF がありません: {src}")
    entries = parse_lora_specs(loras)
    _check_high_precision_targets(src, entries)

    q_list = [str(q).strip() for q in quants if str(q).strip()]
    qbin: Path | None = None
    if q_list:
        if quantize_bin is not None:
            qbin = Path(quantize_bin)
            if not qbin.is_file():
                raise GneError("FILE_NOT_FOUND", f"llama-quantize バイナリが見つかりません: {qbin}")
        else:
            found = shutil.which("llama-quantize")
            if not found:
                raise GneError("FILE_NOT_FOUND", "llama-quantize が PATH に見つかりません (--quantize-bin で指定してください)")
            qbin = Path(found)

    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    base_stem = stem or re.sub(r"[-_.](BF16|F16|F32)$", "", src.stem, flags=re.IGNORECASE)
    bf16_dst = Path(baked_bf16_path) if baked_bf16_path is not None else (od / f"{base_stem}-BF16.gguf")

    if progress:
        progress(0, 1 + len(q_list), f"bake BF16 -> {bf16_dst.name}")
    bf16_rep = bake_lora_inplace(
        src,
        entries,
        bf16_dst,
        in_place=False,
        min_kept_abort=min_kept_abort,
        compute_sha256=compute_sha256 and keep_bf16,
    )

    quant_reports: list[dict] = []
    for idx, qname in enumerate(q_list, 1):
        q_dst = od / f"{base_stem}-{qname}.gguf"
        cmd = [str(qbin)]
        if imatrix_path not in (None, ""):
            cmd += ["--imatrix", str(imatrix_path)]
        if extra_args:
            cmd += [str(a) for a in extra_args]
        cmd += [str(bf16_dst), str(q_dst), qname]
        if threads is not None and int(threads) > 0:
            cmd.append(str(int(threads)))
        if progress:
            progress(idx, 1 + len(q_list), f"quantize {qname} -> {q_dst.name}")
        qt0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not q_dst.is_file():
            q_dst.unlink(missing_ok=True)
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise GneError("QUANTIZE_FAILED", f"llama-quantize ({qname}) が失敗しました (rc={proc.returncode}): {tail}")
        quant_reports.append({
            "quant": qname,
            "path": str(q_dst),
            "bytes": q_dst.stat().st_size,
            "sha256": _sha256_file(q_dst) if compute_sha256 else None,
            "seconds": round(time.perf_counter() - qt0, 2),
        })

    if not keep_bf16 and q_list:
        bf16_dst.unlink(missing_ok=True)
        bf16_rep["removed_after_quant"] = True

    return {
        "src": str(src),
        "out_dir": str(od),
        "bf16": bf16_rep,
        "quants": quant_reports,
        "quantize_bin": str(qbin) if qbin is not None else None,
        "imatrix": str(imatrix_path) if imatrix_path else None,
        "seconds": round(time.perf_counter() - t0, 2),
    }
