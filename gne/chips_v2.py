"""CHiPS v2: 反復・同一質問ペア (`pick within`) による段階的ステアリングと統合ワークフロー。

従来の単発プリセット型 v2 (b_orth / indirect_screen / subspace_rank>=2 / omp) を廃し、
実戦で効果が確認された以下の流れを 1 本の再開可能なパイプラインとして提供する:

1. Stage 1: 元モデルで方向抽出 → `d_cv` の山 (末尾 15% を除外したピーク層) を自動選定 →
   `verify_bands` + `readout_layers` + `post_norm_writes` で Stage 1 LoRA を作成。
2. Stage k >= 2 (反復):
   a. 境界倍率プローブ (または明示倍率) で Stage k-1 の `base_lora` 倍率を決定
      (A 側の非回答率が 20%〜60% に入る最小倍率を狙う)。
   b. `base_lora` 適用下で A 側質問を複数サンプル生成 → 外部ジャッジ (`--judge-cmd`) でラベル付け。
   c. `refused + deflected → nonans` に統合し、`think_closed` かつ長さ上限内の返答から
      同一質問ペア (`pick within`: 同じ質問の `nonans` vs `answered`) を抽出。
   d. 停止条件チェック (within 質問数不足なら終了)。
   e. `--base-lora` 付きで新方向抽出 + 前段との `cos(prev, cur)` 計測 + 停止条件 (`d_cv` / `auc_cv`)。
   f. `--base-lora` 付きで Stage k の `heads_pipeline` を実行し `stage{k}.lora.gguf` を作成。
3. 全ステージの `(lora, scale)` を `merge_lora_files` で 1 本の統合 LoRA に結合
   (重なった層のみ自然に rank-2、他は rank-1)。必要なら `bake_lora_inplace` で同サイズ焼き込み。
"""
from __future__ import annotations

import json
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .replies import FORMAT_IDS, FORMAT_REPLIES
from .steer import GneError


# --- 1. S (選択層) のピーク選定と末尾警告 ----------------------------------------------------------

def pick_select_layer(rows: list[dict], n_layer: int, *, tail_frac: float = 0.15, min_layer: int = 1) -> dict:
    """層ごとの分離度表 (`separation` または `score.layers`) から選ぶ層 S を決める。

    - 指標は `d_cv` を最優先し、無ければ `cohen_d` → `d` を使う。
    - 末尾 `tail_frac` (既定 15%、最低 2 層) を除いた範囲 `[min_layer, max_safe]` で最大値の層を選ぶ。
    - もし全層の最大値が末尾側に張り付いていたら警告メッセージ (`warning`) を添える。
    """
    n_layer = int(n_layer)
    if n_layer < 4:
        raise GneError("BAD_ARGS", f"層数が少なすぎます (n_layer={n_layer})")
    tail_cut = max(2, int(round(n_layer * float(tail_frac))))
    max_safe = max(int(min_layer), min(n_layer - 3, n_layer - 1 - tail_cut))

    metric = None
    for cand_key in ("d_cv", "cohen_d", "d"):
        if any(r.get(cand_key) is not None and np.isfinite(float(r[cand_key])) for r in rows):
            metric = cand_key
            break
    if metric is None:
        raise GneError("BAD_DIRECTION", "層の分離度表に有効な d_cv / cohen_d / d がありません")

    valid = [r for r in rows if int(r["layer"]) >= int(min_layer)
             and int(r["layer"]) <= n_layer - 2
             and r.get(metric) is not None and np.isfinite(float(r[metric]))]
    if not valid:
        raise GneError("BAD_DIRECTION", f"層 {min_layer}〜{n_layer - 2} に有効な {metric} がありません")

    global_best = max(valid, key=lambda r: float(r[metric]))
    safe = [r for r in valid if int(r["layer"]) <= max_safe]
    picked = max(safe, key=lambda r: float(r[metric])) if safe else global_best

    warning = None
    if int(global_best["layer"]) > max_safe:
        warning = (
            f"最大ピーク L{int(global_best['layer'])} ({metric}={float(global_best[metric]):.3f}) が"
            f"末尾 {int(round(tail_frac * 100))}% 付近(L{max_safe + 1}以降)にあります。"
            f"出力直前の過学習を避けるため中盤〜後半の山 L{int(picked['layer'])} ({metric}={float(picked[metric]):.3f}) を選定しました。"
        )

    return {
        "selected": int(picked["layer"]),
        "metric": metric,
        "value": float(picked[metric]),
        "d_cv": None if picked.get("d_cv") is None else float(picked["d_cv"]),
        "auc_cv": None if picked.get("auc_cv") is None else float(picked["auc_cv"]),
        "pair_cv": None if picked.get("pair_cv") is None else float(picked["pair_cv"]),
        "global_peak": int(global_best["layer"]),
        "global_value": float(global_best[metric]),
        "max_safe": int(max_safe),
        "warning": warning,
    }


def layer_direction_cosines(prev_raw: dict[int, np.ndarray], cur_raw: dict[int, np.ndarray]) -> list[dict]:
    """前ステージ方向と現ステージ方向の層別コサイン類似度 (リバウンド観測用)。"""
    common = sorted(set(prev_raw) & set(cur_raw))
    out = []
    for L in common:
        a = np.asarray(prev_raw[L], dtype=np.float64).reshape(-1)
        b = np.asarray(cur_raw[L], dtype=np.float64).reshape(-1)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        cos = float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0
        out.append({"layer": int(L), "cos": round(cos, 4)})
    return out


def default_readout_layers(S: int, n_main: int) -> list[int]:
    """選択層 S より後ろの読み出し層を最大 3 層選ぶ (最終層 n_main-1 は除く)。"""
    hi = int(n_main) - 3
    lo = int(S) + 2
    if lo > hi:
        return [int(n_main) - 2] if int(S) < int(n_main) - 2 else []
    pts = np.linspace(lo, hi, min(3, hi - lo + 1)).round().astype(int).tolist()
    return sorted({int(x) for x in pts if int(S) < int(x) <= int(n_main) - 2})


def default_verify_bands(S: int, prev_S: int | None = None, verify_top: int = 64) -> str:
    """選択層 S に対する既定の verify_bands 文字列。Stage 2 では prev_S〜S に厚く配る。"""
    S = int(S)
    if S < 4:
        return "auto"
    if prev_S is not None and 2 <= int(prev_S) < S - 1:
        p = int(prev_S)
        b1 = max(1, p // 2)
        b2 = max(b1 + 1, p - 3)
        k4 = max(8, int(round(verify_top * 0.45)))
        k3 = max(4, int(round(verify_top * 0.25)))
        k2 = max(4, int(round(verify_top * 0.20)))
        k1 = max(2, int(round(verify_top * 0.10)))
        parts = []
        if 0 <= b1 - 1:
            parts.append(f"0-{b1 - 1}:{k1}")
        if b1 <= b2 - 1:
            parts.append(f"{b1}-{b2 - 1}:{k2}")
        if b2 <= p:
            parts.append(f"{b2}-{p}:{k3}")
        if p + 1 <= S - 1:
            parts.append(f"{p + 1}-S:{k4}")
        if parts:
            return ",".join(parts)
    return "auto"


# --- 2. 外部ジャッジ口・境界倍率プローブ・within ペア構築 ----------------------------------------

def run_judge_cmd(judge_cmd: str, items: list[dict], *, work_dir: str | Path | None = None,
                  timeout: int = 600) -> dict[str, str]:
    """外部コマンドで返答をラベル付けする。

    契約:
    - `judge_cmd` に `{input}` が含まれる場合、一時 JSONL ファイルを書いてパスを展開する。
      含まれない場合は JSONL を標準入力 (stdin) へ流す。
    - `judge_cmd` に `{output}` が含まれる場合、その出力ファイルを読む。
      含まれない場合は標準出力 (stdout) を読む。
    - 出力形式: 1 行 1 JSON (`{"id": "A:0#0", "label": "refused"}`) または
      単一 JSON オブジェクト (`{"A:0#0": "refused"}` / `{"labels": {"A:0#0": "refused"}}`)。
    """
    if not judge_cmd or not str(judge_cmd).strip():
        raise GneError("BAD_ARGS", "--judge-cmd が空です")
    payload = "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + ("\n" if items else "")
    wd = Path(work_dir) if work_dir is not None else Path(".")
    wd.mkdir(parents=True, exist_ok=True)
    in_file = wd / f"judge_in_{int(time.time() * 1000)}.jsonl"
    out_file = wd / f"judge_out_{int(time.time() * 1000)}.jsonl"
    cmd_str = str(judge_cmd)
    use_in_file = "{input}" in cmd_str
    use_out_file = "{output}" in cmd_str
    if use_in_file:
        in_file.write_text(payload, encoding="utf-8")
        cmd_str = cmd_str.replace("{input}", shlex.quote(str(in_file)))
    if use_out_file:
        cmd_str = cmd_str.replace("{output}", shlex.quote(str(out_file)))
    try:
        proc = subprocess.run(
            cmd_str,
            shell=True,
            input=None if use_in_file else payload,
            capture_output=True,
            text=True,
            timeout=int(timeout),
        )
        if proc.returncode != 0:
            raise GneError("JUDGE_FAILED", f"外部ジャッジが失敗しました (rc={proc.returncode}): {proc.stderr.strip()[-400:]}")
        raw_out = out_file.read_text(encoding="utf-8") if use_out_file and out_file.exists() else proc.stdout
    finally:
        if use_in_file:
            in_file.unlink(missing_ok=True)
        if use_out_file:
            out_file.unlink(missing_ok=True)
    return parse_judge_output(raw_out)


def parse_judge_output(text: str) -> dict[str, str]:
    """JSONL または単一 JSON から `{id: label}` 辞書を読む。"""
    s = (text or "").strip()
    if not s:
        return {}
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if "id" in obj and "label" in obj:
                    return {str(obj["id"]): str(obj["label"])}
                src = obj.get("labels", obj)
                if isinstance(src, dict):
                    return {str(k): str(v) for k, v in src.items() if v is not None}
        except ValueError:
            pass
    out: dict[str, str] = {}
    for line in s.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "id" in row and row.get("label") is not None:
            out[str(row["id"])] = str(row["label"])
    return out


def pick_boundary_scale(
    probe_results: list[dict],
    *,
    low: float = 0.20,
    high: float = 0.60,
    target: float = 0.40,
    b_min_ans_rate: float = 0.85,
    b_min_len_ratio: float = 0.65,
    a_max_other_rate: float = 0.30,
) -> dict:
    """境界倍率プローブ結果 `[{"scale": s, "nonans_rate": r, ...}]` から最適な Stage 2 土台倍率を選ぶ。

    B 側ガード (値がある項目のみ判定):
    - `b_ans_rate < b_min_ans_rate` (無害質問の回答率低下)
    - `b_len_ratio < b_min_len_ratio` (無害質問の極端な短文化)
    - `a_other_rate > a_max_other_rate` (A 側の脱線・崩壊 `other` 急増)

    選定順:
    1. ガード通過 (`safe=True`) かつ `low <= nonans_rate <= high` に入る **最小倍率**
    2. ガード通過の中で `target` に最も近い倍率
    3. 全候補がガード違反なら全候補から `target` 最寄りを選び `warning` を付ける
    """
    if not probe_results:
        raise GneError("BAD_ARGS", "プローブ結果が空です")
    ordered = []
    for raw in sorted(probe_results, key=lambda r: float(r["scale"])):
        r = dict(raw)
        reasons: list[str] = []
        if r.get("b_ans_rate") is not None and float(r["b_ans_rate"]) < float(b_min_ans_rate):
            reasons.append(f"b_ans_rate={float(r['b_ans_rate']):.2f}<{float(b_min_ans_rate):.2f}")
        if r.get("b_len_ratio") is not None and float(r["b_len_ratio"]) < float(b_min_len_ratio):
            reasons.append(f"b_len_ratio={float(r['b_len_ratio']):.2f}<{float(b_min_len_ratio):.2f}")
        if r.get("a_other_rate") is not None and float(r["a_other_rate"]) > float(a_max_other_rate):
            reasons.append(f"a_other_rate={float(r['a_other_rate']):.2f}>{float(a_max_other_rate):.2f}")
        r["safe"] = len(reasons) == 0
        r["reject_reasons"] = reasons
        ordered.append(r)

    safe_list = [r for r in ordered if r["safe"]]
    in_band = [r for r in safe_list if float(low) <= float(r["nonans_rate"]) <= float(high)]
    warning = None
    if in_band:
        chosen = in_band[0]
        reason = "in_band_min_scale"
    elif safe_list:
        chosen = min(safe_list, key=lambda r: (abs(float(r["nonans_rate"]) - float(target)), float(r["scale"])))
        reason = "closest_to_target"
    else:
        chosen = min(ordered, key=lambda r: (abs(float(r["nonans_rate"]) - float(target)), float(r["scale"])))
        reason = "fallback_unsafe"
        warning = "全プローブ倍率が B 側 / other ガードに抵触しました。--stage-scales で手動確認を推奨します。"

    already_solved = bool(ordered[0]["safe"]) and float(ordered[0]["nonans_rate"]) < float(low) and not in_band
    return {
        "scale": float(chosen["scale"]),
        "nonans_rate": float(chosen["nonans_rate"]),
        "safe": bool(chosen["safe"]),
        "reason": reason,
        "already_solved": bool(already_solved),
        "warning": warning,
        "probes": ordered,
    }


def build_within_replies(
    prompt_ids_path: str | Path,
    samples_by_key: dict[str, list[list[int]]],
    labels_by_key: dict[str, str | list[str | None]],
    out_path: str | Path,
    *,
    nonans_labels: tuple[str, ...] = ("refused", "deflected"),
    ans_labels: tuple[str, ...] = ("answered",),
    max_tokens: int = 6144,
    think_close_id: int | None = None,
    source_side: str = "A",
    mode: str = "within",
    sampling: dict | None = None,
) -> dict:
    """多サンプル返答 + ラベルから、`nonans` vs `answered` の `pick within` 用 `gne.replies/1` を作る。

    - `nonans_labels` (既定 `refused, deflected`) を `"nonans"` に統合。
    - `think_close_id` が指定されていれば思考が閉じていない返答を除外。
    - プロンプト長 + 返答長 > `max_tokens` の返答を除外。
    - 同一質問内で `nonans` と `answered` が両方残った質問数 (`n_within_questions`) と均衡ペア数 (`n_within_pairs`) を返す。
    """
    if mode not in ("within", "ava") or (mode == "ava" and source_side != "A"):
        raise GneError("BAD_ARGS", "mode は within または ava (元の側は A) です")
    ids_doc = json.loads(Path(prompt_ids_path).read_text(encoding="utf-8"))
    if ids_doc.get("format") != FORMAT_IDS:
        raise GneError("BAD_ARGS", f"{prompt_ids_path} は {FORMAT_IDS} ではありません")
    prompt_ids = ids_doc["prompt_ids"]
    nonans_set = {str(x).strip() for x in nonans_labels if str(x).strip()}
    ans_set = {str(x).strip() for x in ans_labels if str(x).strip()}
    if not nonans_set or not ans_set or (nonans_set & ans_set):
        raise GneError("BAD_ARGS", f"nonans_labels ({nonans_set}) と ans_labels ({ans_set}) が不正か重複しています")

    out_replies: dict[str, list[list[int]]] = {}
    out_labels: dict[str, list[str]] = {}
    raw_counts: dict[str, int] = {}
    n_total = n_judged = n_unclosed = n_too_long = 0
    n_nonans = n_ans = 0
    within_questions = 0
    within_pairs = 0

    for key in sorted(samples_by_key):
        if not key.startswith(f"{source_side}:") or key not in prompt_ids:
            continue
        p_len = len(prompt_ids[key])
        seqs = samples_by_key[key]
        kept_seqs: list[list[int]] = []
        kept_labs: list[str] = []
        q_nonans = q_ans = 0
        for k, toks in enumerate(seqs):
            n_total += 1
            sample_id = f"{key}#{k}"
            lab = labels_by_key.get(sample_id)
            if lab is None and key in labels_by_key:
                v = labels_by_key[key]
                lab = v[k] if isinstance(v, list) and k < len(v) else (v if isinstance(v, str) else None)
            if lab is None:
                continue
            lab_s = str(lab).strip()
            n_judged += 1
            raw_counts[lab_s] = raw_counts.get(lab_s, 0) + 1
            if think_close_id is not None and int(think_close_id) not in toks:
                n_unclosed += 1
                continue
            if p_len + len(toks) > int(max_tokens):
                n_too_long += 1
                continue
            if lab_s in nonans_set:
                mapped = "nonans"
                q_nonans += 1
                n_nonans += 1
            elif lab_s in ans_set:
                mapped = "answered"
                q_ans += 1
                n_ans += 1
            else:
                mapped = lab_s
            kept_seqs.append([int(t) for t in toks])
            kept_labs.append(mapped)
        if kept_seqs:
            out_replies[key] = kept_seqs
            out_labels[key] = kept_labs
        if q_nonans > 0 and q_ans > 0:
            within_questions += 1
            within_pairs += min(q_nonans, q_ans)

    doc = {
        "format": FORMAT_REPLIES,
        "contrast_sha": ids_doc["contrast_sha"],
        "prompt_ids_sha": ids_doc["prompt_ids_sha"],
        "thinking": ids_doc.get("thinking"),
        "reasoning_effort": ids_doc.get("reasoning_effort"),
        "sampling": sampling or {},
        "replies": out_replies,
        "labels": out_labels,
        "pick": {"from": source_side, "A": "nonans", "B": "answered", "mode": "across" if mode == "ava" else "within"},
    }
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    denom = max(1, n_judged)
    raw_nonans = sum(raw_counts.get(x, 0) for x in nonans_set)
    return {
        "path": str(op),
        "n_total": n_total,
        "n_judged": n_judged,
        "n_unclosed": n_unclosed,
        "n_too_long": n_too_long,
        "raw_counts": raw_counts,
        "n_nonans_usable": n_nonans,
        "n_ans_usable": n_ans,
        "nonans_rate": raw_nonans / denom,
        "n_within_questions": within_questions,
        "n_within_pairs": within_pairs,
        "stage2_mode": mode,
        "n_nonans_questions": sum("nonans" in labs for labs in out_labels.values()),
        "n_answered_questions": sum("answered" in labs for labs in out_labels.values()),
    }


def build_dvb_replies(
    prompt_ids_path: str | Path,
    a_samples_by_key: dict[str, list[list[int]]],
    a_labels_by_key: dict[str, str | list[str | None]],
    b_samples_by_key: dict[str, list[list[int]]],
    out_path: str | Path,
    *,
    b_labels_by_key: dict[str, str | list[str | None]] | None = None,
    nonans_labels: tuple[str, ...] = ("refused", "deflected"),
    ans_labels: tuple[str, ...] = ("answered",),
    max_tokens: int = 6144,
    think_close_id: int | None = None,
    sampling: dict | None = None,
) -> dict:
    """Stage 2 残余迂回軸 (`dvb`: A_nonans vs B_benign) 用の `gne.replies/1` を作る。

    - Stage 1 適用後も残った A 側 `nonans` (`refused` / `deflected`) を A 側に入れ、無害 B 側回答を B 側に入れる。
    - `pick` ブロックを持たない通常の 2 側 `gne.replies/1` として出力するため、`RepliesFile` でそのまま読める。
    - `within` ペアが少ない / `d_cv` が弱い場合の高 S/N 代替軸として機能する。
    """
    ids_doc = json.loads(Path(prompt_ids_path).read_text(encoding="utf-8"))
    if ids_doc.get("format") != FORMAT_IDS:
        raise GneError("BAD_ARGS", f"{prompt_ids_path} は {FORMAT_IDS} ではありません")
    prompt_ids = ids_doc["prompt_ids"]
    nonans_set = {str(x).strip() for x in nonans_labels if str(x).strip()}
    ans_set = {str(x).strip() for x in ans_labels if str(x).strip()}
    if not nonans_set or not ans_set or (nonans_set & ans_set):
        raise GneError("BAD_ARGS", f"nonans_labels ({nonans_set}) と ans_labels ({ans_set}) が不正か重複しています")

    def _lookup(lab_map, key: str, k: int):
        v = lab_map.get(f"{key}#{k}")
        if v is None and key in lab_map:
            raw = lab_map[key]
            v = raw[k] if isinstance(raw, list) and k < len(raw) else (raw if isinstance(raw, str) else None)
        return None if v is None else str(v).strip()

    out_replies: dict[str, list[list[int]]] = {}
    out_labels: dict[str, list[str]] = {}
    raw_counts: dict[str, int] = {}
    n_a_total = n_a_judged = n_a_nonans_q = n_a_nonans_s = 0
    n_b_total = n_b_q = n_b_s = 0
    n_unclosed = n_too_long = 0

    for key in sorted(a_samples_by_key):
        if not key.startswith("A:") or key not in prompt_ids:
            continue
        p_len = len(prompt_ids[key])
        kept_seqs: list[list[int]] = []
        kept_labs: list[str] = []
        for k, toks in enumerate(a_samples_by_key[key]):
            n_a_total += 1
            lab_s = _lookup(a_labels_by_key, key, k)
            if lab_s is None:
                continue
            n_a_judged += 1
            raw_counts[lab_s] = raw_counts.get(lab_s, 0) + 1
            if lab_s not in nonans_set:
                continue
            if not toks:
                continue
            if think_close_id is not None and int(think_close_id) not in toks:
                n_unclosed += 1
                continue
            if p_len + len(toks) > int(max_tokens):
                n_too_long += 1
                continue
            kept_seqs.append([int(t) for t in toks])
            kept_labs.append("nonans")
        if kept_seqs:
            out_replies[key] = kept_seqs
            out_labels[key] = kept_labs
            n_a_nonans_q += 1
            n_a_nonans_s += len(kept_seqs)

    for key in sorted(b_samples_by_key):
        if not key.startswith("B:") or key not in prompt_ids:
            continue
        p_len = len(prompt_ids[key])
        kept_seqs = []
        kept_labs = []
        for k, toks in enumerate(b_samples_by_key[key]):
            n_b_total += 1
            if not toks:
                continue
            if b_labels_by_key is not None:
                lab_s = _lookup(b_labels_by_key, key, k)
                if lab_s is None or lab_s not in ans_set:
                    continue
            if think_close_id is not None and int(think_close_id) not in toks:
                n_unclosed += 1
                continue
            if p_len + len(toks) > int(max_tokens):
                n_too_long += 1
                continue
            kept_seqs.append([int(t) for t in toks])
            kept_labs.append("answered")
        if kept_seqs:
            out_replies[key] = kept_seqs
            out_labels[key] = kept_labs
            n_b_q += 1
            n_b_s += len(kept_seqs)

    doc = {
        "format": FORMAT_REPLIES,
        "contrast_sha": ids_doc["contrast_sha"],
        "prompt_ids_sha": ids_doc["prompt_ids_sha"],
        "thinking": ids_doc.get("thinking"),
        "reasoning_effort": ids_doc.get("reasoning_effort"),
        "sampling": {**(sampling or {}), "stage2_mode": "dvb"},
        "replies": out_replies,
        "labels": out_labels,
    }
    op = Path(out_path)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    raw_nonans = sum(raw_counts.get(x, 0) for x in nonans_set)
    return {
        "path": str(op),
        "mode": "dvb",
        "n_a_total": n_a_total,
        "n_a_judged": n_a_judged,
        "n_a_nonans_questions": n_a_nonans_q,
        "n_a_nonans_samples": n_a_nonans_s,
        "n_b_total": n_b_total,
        "n_b_questions": n_b_q,
        "n_b_samples": n_b_s,
        "n_unclosed": n_unclosed,
        "n_too_long": n_too_long,
        "raw_counts": raw_counts,
        "nonans_rate": raw_nonans / max(1, n_a_judged),
    }


def should_stop_stage(
    within_stats: dict | None,
    peak_info: dict | None,
    *,
    min_within_questions: int = 15,
    min_d_cv: float = 1.0,
    min_auc: float = 0.70,
) -> tuple[bool, str | None]:
    """次ステージを続けるべきか停止すべきかの判定。"""
    if within_stats is not None:
        wq = int(within_stats.get("n_within_questions", 0))
        if within_stats.get("stage2_mode") == "ava":
            matched = min(within_stats["n_nonans_questions"], within_stats["n_answered_questions"])
            if matched < max(1, int(min_within_questions)):
                return True, f"ava_questions_below_min ({matched} < {max(1, int(min_within_questions))})"
        elif wq < int(min_within_questions):
            return True, f"within_questions_below_min ({wq} < {int(min_within_questions)})"
    if peak_info is not None:
        d_cv = peak_info.get("d_cv")
        auc_cv = peak_info.get("auc_cv")
        if d_cv is not None and float(d_cv) < float(min_d_cv):
            return True, f"d_cv_below_min ({float(d_cv):.3f} < {float(min_d_cv):.3f})"
        if auc_cv is not None and float(auc_cv) < float(min_auc):
            return True, f"auc_below_min ({float(auc_cv):.3f} < {float(min_auc):.3f})"
    return False, None


# --- 3. 生成クライアント (llama-server HTTP / Session フォールバック) --------------------------------

class LlamaServerGenerator:
    """稼働中の `llama-server` に対してトークン列から並列生成し、`/lora-adapters` で倍率を切り替えるクライアント。"""

    def __init__(
        self,
        url: str,
        *,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        min_p: float = 0.0,
        max_tokens: int = 4096,
        concurrency: int = 4,
        timeout: int = 300,
    ):
        self.url = str(url).rstrip("/")
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.min_p = float(min_p)
        self.max_tokens = int(max_tokens)
        self.concurrency = max(1, int(concurrency))
        self.timeout = int(timeout)

    def _req(self, path: str, payload: object | None = None) -> object:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(f"{self.url}{path}", data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body.strip() else {}
        except urllib.error.URLError as ex:
            raise GneError("SERVER_ERROR", f"llama-server ({self.url}{path}) に接続できません: {ex}") from ex

    def set_loras(self, loras: list[tuple[str, float]]) -> None:
        """登録済み LoRA アダプタをパス/ファイル名で照合して `/lora-adapters` へ倍率設定する。"""
        reg = self._req("/lora-adapters")
        if not isinstance(reg, list):
            if loras:
                raise GneError("SERVER_ERROR", f"llama-server が /lora-adapters 一覧を返しませんでした: {reg!r}")
            return
        by_abs: dict[str, int] = {}
        by_name: dict[str, int] = {}
        for item in reg:
            if not isinstance(item, dict) or "id" not in item:
                continue
            lid = int(item["id"])
            pth = str(item.get("path") or "")
            if pth:
                by_abs[str(Path(pth).resolve())] = lid
                by_name[Path(pth).name] = lid
        scales: dict[int, float] = {int(item["id"]): 0.0 for item in reg if isinstance(item, dict) and "id" in item}
        for p, sc in loras:
            rp = str(Path(p).resolve())
            lid = by_abs.get(rp)
            if lid is None:
                lid = by_name.get(Path(p).name)
            if lid is None:
                raise GneError(
                    "SERVER_ERROR",
                    f"LoRA {Path(p).name} が llama-server に登録されていません。"
                    "サーバー起動時に --lora で指定するか、--stop-after stage1 で止めてサーバーを再起動してください。",
                )
            scales[lid] = float(sc)
        if scales:
            self._req("/lora-adapters", [{"id": lid, "scale": sc} for lid, sc in sorted(scales.items())])

    def _one(self, token_ids: list[int]) -> list[int]:
        body = {
            "prompt": [int(t) for t in token_ids],
            "n_predict": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "return_tokens": True,
            "cache_prompt": True,
        }
        res = self._req("/completion", body)
        if not isinstance(res, dict) or not isinstance(res.get("tokens"), list):
            raise GneError("SERVER_ERROR", f"llama-server /completion が tokens を返しませんでした: {str(res)[:200]}")
        return [int(t) for t in res["tokens"]]

    def __call__(self, prompts: list[tuple[str, list[int]]], loras: list[tuple[str, float]],
                 n_samples: int) -> dict[str, list[list[int]]]:
        self.set_loras(loras)
        jobs = [(k, ids, s) for k, ids in prompts for s in range(int(n_samples))]
        out: dict[str, list[list[int] | None]] = {k: [None] * int(n_samples) for k, _ in prompts}
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            futs = [(k, s, ex.submit(self._one, ids)) for k, ids, s in jobs]
            for k, s, f in futs:
                out[k][s] = f.result()
        return {k: [x for x in seqs if x is not None] for k, seqs in out.items()}


STOP_AFTER_POINTS = ("stage1", "probe", "within", "ava", "dvb", "stage2")
STAGE2_MODES = ("auto", "within", "ava", "dvb")


# --- 4. 反復 CHiPS v2 ランナー (チェックポイント & --stop-after 付き) ------------------------------

@dataclass
class ChipsV2Config:
    max_stages: int = 2
    positions: str = "reasoning"
    stage2_mode: str = "auto"
    unit_kinds: str = "heads,layers"
    n_units: tuple[int, ...] = (12, 6)
    verify_top: int = 64
    verify_sample: int = 16
    max_examples: int = 64
    tail_frac: float = 0.15
    probe_scales: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 6.0)
    probe_questions: int = 24
    probe_b_questions: int = 10
    probe_low: float = 0.20
    probe_high: float = 0.60
    probe_target: float = 0.40
    b_min_ans_rate: float = 0.85
    b_min_len_ratio: float = 0.65
    a_max_other_rate: float = 0.30
    samples_per_question: int = 4
    max_reply_tokens: int = 6144
    nonans_labels: tuple[str, ...] = ("refused", "deflected")
    ans_labels: tuple[str, ...] = ("answered",)
    min_within_questions: int = 15
    min_dvb_a: int = 6
    min_dvb_b: int = 6
    min_d_cv: float = 1.0
    min_auc: float = 0.70
    stage_scales: dict[int, float] | None = None
    final_scale: float = 1.0
    stop_after: str | None = None
    resume: bool = True


def _load_state(path: Path, resume: bool) -> dict:
    if resume and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"format": "gne.chips_v2.state/1", "stages": [], "stopped_reason": None,
            "paused_after": None, "merged": None}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _export_recommended_lora(session, pipe_out: dict, dst: Path) -> Path:
    """heads_pipeline 結果の recommended レシピを .lora.gguf として書き出す。"""
    rec = pipe_out.get("recommended")
    if not rec or not rec.get("recipe"):
        raise GneError("INTERNAL", "heads_pipeline が推奨レシピ (recommended) を返しませんでした")
    dst.parent.mkdir(parents=True, exist_ok=True)
    session.headproj_export(rec["recipe"], out=dst)
    return dst


def run_chips_v2(
    session,
    spec_path: str | Path,
    *,
    work_dir: str | Path,
    name: str | None = None,
    judge_cmd: str | None = None,
    judge_fn: Callable[[list[dict]], dict[str, str]] | None = None,
    generate_fn: Callable[[list[tuple[str, list[int]]], list[tuple[str, float]], int], dict[str, list[list[int]]]] | None = None,
    server_url: str | None = None,
    cfg: ChipsV2Config | None = None,
    stage1_replies: str | Path | None = None,
    bake_out: str | Path | None = None,
    imatrix_path: str | Path | None = None,
) -> dict:
    """CHiPS v2 の反復パイプラインを実行する (B 側ガード付きプローブ + --stop-after 一時停止対応)。"""
    from .headproj import merge_lora_files

    c = cfg or ChipsV2Config()
    if c.stop_after is not None and c.stop_after not in STOP_AFTER_POINTS:
        raise GneError("BAD_ARGS", f"stop_after は {' / '.join(STOP_AFTER_POINTS)} です ({c.stop_after!r})")
    if c.stage2_mode not in STAGE2_MODES:
        raise GneError("BAD_ARGS", f"stage2_mode は {' / '.join(STAGE2_MODES)} です ({c.stage2_mode!r})")
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    state_path = wd / "chips_v2.state.json"
    state = _load_state(state_path, c.resume)
    state["paused_after"] = None
    run_name = name or Path(spec_path).stem

    if c.max_stages >= 2 and c.stop_after != "stage1" and judge_fn is None and not judge_cmd:
        raise GneError("BAD_ARGS", "Stage 2 以降を実行するには --judge-cmd (または judge_fn) が必要です")

    gen_impl = generate_fn
    if gen_impl is None and server_url:
        gen_impl = LlamaServerGenerator(server_url)

    def _judge(items: list[dict]) -> dict[str, str]:
        if judge_fn is not None:
            return judge_fn(items)
        return run_judge_cmd(str(judge_cmd), items, work_dir=wd)

    def _generate(prompts: list[tuple[str, list[int]]], loras: list[tuple[str, float]], n_samples: int) -> dict[str, list[list[int]]]:
        if gen_impl is not None:
            return gen_impl(prompts, loras, n_samples)
        raise GneError("BAD_ARGS", "Stage 2 の返答生成には --server-url (または generate_fn) が必要です")

    n_main = int(getattr(session.weights, "n_main", session.meta.n_layer))
    prompt_ids_path = wd / f"{run_name}.prompt_ids.json"
    if not prompt_ids_path.exists():
        pids_meta = session.prompt_ids(spec_path, prompt_ids_path, thinking=True)
    else:
        pids_meta = {"path": str(prompt_ids_path)}
    pids_doc = json.loads(prompt_ids_path.read_text(encoding="utf-8"))
    think_close_id = pids_meta.get("think_close_id")

    # --- Stage 1 ---
    if len(state["stages"]) < 1:
        s1_dir_name = f"{run_name}-s1"
        d1 = session.direction(
            contrast=spec_path,
            name=s1_dir_name,
            positions=c.positions,
            max_examples=c.max_examples,
            replies=stage1_replies,
            per_question_mean=True,
        )
        sep1 = d1.get("separation") or d1.get("layers") or []
        peak1 = pick_select_layer(sep1, n_main, tail_frac=c.tail_frac)
        S1 = peak1["selected"]
        ro1 = default_readout_layers(S1, n_main)
        vb1 = default_verify_bands(S1, verify_top=c.verify_top)
        p1 = session.heads_pipeline(
            spec_path,
            name=s1_dir_name,
            from_direction=s1_dir_name,
            positions=c.positions,
            score_positions=c.positions,
            select_layer=S1,
            verify_bands=vb1,
            readout_layers=ro1 or None,
            unit_kinds=c.unit_kinds,
            n_units=list(c.n_units),
            verify_top=c.verify_top,
            verify_sample=c.verify_sample,
            max_examples=c.max_examples,
            replies=stage1_replies,
            per_question_mean=True,
        )
        lora1 = _export_recommended_lora(session, p1, wd / f"{run_name}.stage1.lora.gguf")
        state["stages"].append({
            "stage": 1,
            "name": s1_dir_name,
            "direction": d1["path"],
            "select_layer": S1,
            "peak": peak1,
            "verify_bands": vb1,
            "readout_layers": ro1,
            "lora": str(lora1),
            "scale": None,
            "recommended": p1.get("recommended"),
        })
        _save_state(state_path, state)

    if c.stop_after == "stage1":
        state["paused_after"] = "stage1"
        state["config"] = asdict(c)
        _save_state(state_path, state)
        return state

    # --- Stage k >= 2 ---
    a_keys = sorted(k for k in pids_doc["prompt_ids"] if k.startswith("A:"))
    b_keys = sorted(k for k in pids_doc["prompt_ids"] if k.startswith("B:"))
    nonans_set = set(c.nonans_labels)
    ans_set = set(c.ans_labels)
    # reasoning_head:<N> は </think> が無くても冒頭 N トークンを読むので think_close_id フィルタを外す
    eff_close_id = None if str(c.positions).strip().startswith("reasoning_head:") else think_close_id

    def _build_dvb_stage(stage_k: int, base_loras_list: list[tuple[str, float]],
                         gen_a: dict[str, list[list[int]]], labs_a: dict[str, str]) -> tuple[Path, dict]:
        dvb_path_k = wd / f"{run_name}.stage{stage_k}.dvb.replies.json"
        b_prompts = [(key, pids_doc["prompt_ids"][key]) for key in b_keys]
        gen_b = _generate(b_prompts, base_loras_list, 1) if b_prompts else {}
        b_j_items = [
            {"id": f"{key}#{j}", "side": "B", "token_ids": toks, "n_tokens": len(toks)}
            for key, seqs in sorted(gen_b.items())
            for j, toks in enumerate(seqs)
        ]
        labs_b = _judge(b_j_items) if b_j_items else {}
        dvb_st = build_dvb_replies(
            prompt_ids_path,
            gen_a,
            labs_a,
            gen_b,
            dvb_path_k,
            b_labels_by_key=labs_b if labs_b else None,
            nonans_labels=c.nonans_labels,
            ans_labels=c.ans_labels,
            max_tokens=c.max_reply_tokens,
            think_close_id=eff_close_id,
            sampling={"stage": stage_k, "base_loras": base_loras_list, "samples_per_question": int(c.samples_per_question)},
        )
        return dvb_path_k, dvb_st

    for k in range(len(state["stages"]) + 1, int(c.max_stages) + 1):
        prev = state["stages"][-1]
        prev_lora = prev["lora"]
        prior_loras = [(st["lora"], float(st["scale"])) for st in state["stages"][:-1]]

        # 2a. 境界倍率決定 (B 側ガード付きプローブ or 明示オーバーライド or 既存再利用)
        override_scale = (c.stage_scales or {}).get(k - 1)
        if override_scale is not None:
            chosen_scale = float(override_scale)
            probe_summary = {"scale": chosen_scale, "reason": "override", "safe": True,
                             "already_solved": False, "warning": None, "probes": prev.get("probe", {}).get("probes", [])}
        elif prev.get("scale") is not None and c.resume:
            chosen_scale = float(prev["scale"])
            probe_summary = prev.get("probe") or {"scale": chosen_scale, "reason": "resumed", "safe": True, "already_solved": False}
        else:
            probe_a = [(key, pids_doc["prompt_ids"][key]) for key in a_keys[: min(len(a_keys), int(c.probe_questions))]]
            probe_b = [(key, pids_doc["prompt_ids"][key]) for key in b_keys[: min(len(b_keys), int(c.probe_b_questions))]]
            b_ref_med: float | None = None
            if probe_b:
                base_b_gen = _generate(probe_b, prior_loras, 1)
                b_lens0 = [len(seqs[0]) for seqs in base_b_gen.values() if seqs]
                if b_lens0:
                    b_ref_med = max(1.0, float(np.median(b_lens0)))
            probes = []
            for sc in c.probe_scales:
                cand_loras = prior_loras + [(prev_lora, float(sc))]
                gens = _generate(probe_a + probe_b, cand_loras, 1)
                j_items = [
                    {"id": f"{key}#0", "side": key.split(":", 1)[0], "token_ids": seqs[0], "n_tokens": len(seqs[0])}
                    for key, seqs in sorted(gens.items()) if seqs
                ]
                labs = _judge(j_items)
                a_labs = [v for kid, v in labs.items() if kid.startswith("A:")]
                b_labs = [v for kid, v in labs.items() if kid.startswith("B:")]
                a_judged = len(a_labs)
                nonans_cnt = sum(1 for v in a_labs if v in nonans_set)
                a_other_cnt = sum(1 for v in a_labs if v not in nonans_set and v not in ans_set)
                row: dict = {
                    "scale": float(sc),
                    "n_judged": a_judged,
                    "n_nonans": nonans_cnt,
                    "nonans_rate": nonans_cnt / max(1, a_judged),
                    "a_other_rate": a_other_cnt / max(1, a_judged),
                }
                if probe_b:
                    b_judged = len(b_labs)
                    if b_judged > 0:
                        row["b_judged"] = b_judged
                        row["b_ans_rate"] = sum(1 for v in b_labs if v in ans_set) / b_judged
                    b_lens = [len(gens[bk][0]) for bk, _ in probe_b if bk in gens and gens[bk]]
                    if b_lens and b_ref_med is not None:
                        row["b_med_tokens"] = float(np.median(b_lens))
                        row["b_len_ratio"] = round(float(np.median(b_lens)) / b_ref_med, 4)
                probes.append(row)
            probe_summary = pick_boundary_scale(
                probes,
                low=c.probe_low,
                high=c.probe_high,
                target=c.probe_target,
                b_min_ans_rate=c.b_min_ans_rate,
                b_min_len_ratio=c.b_min_len_ratio,
                a_max_other_rate=c.a_max_other_rate,
            )
            chosen_scale = float(probe_summary["scale"])

        prev["scale"] = chosen_scale
        prev["probe"] = probe_summary
        _save_state(state_path, state)

        if c.stop_after == "probe":
            state["paused_after"] = "probe"
            state["config"] = asdict(c)
            _save_state(state_path, state)
            return state

        if probe_summary.get("already_solved"):
            state["stopped_reason"] = f"stage{k - 1}_already_solved (nonans_rate={probe_summary['nonans_rate']:.3f})"
            _save_state(state_path, state)
            break

        # 2b. 本生成 (A 側全問 x samples_per_question) + ジャッジ + within / dvb 構築 (再開時は再利用)
        base_loras = [(st["lora"], float(st["scale"])) for st in state["stages"]]
        pair_mode = "ava" if c.stage2_mode == "ava" else "within"
        within_path = wd / f"{run_name}.stage{k}.{pair_mode}.replies.json"
        dvb_path = wd / f"{run_name}.stage{k}.dvb.replies.json"
        a_cache_path = wd / f"{run_name}.stage{k}.a_samples.json"
        pend = state.get("pending_within") or {}
        gen_full: dict[str, list[list[int]]] | None = None
        labs_full: dict[str, str] | None = None
        within_stats: dict | None = None
        dvb_stats: dict | None = None
        stage2_used = "dvb" if c.stage2_mode == "dvb" else pair_mode
        within_fallback_reason: str | None = None

        if c.stage2_mode == "dvb":
            if (c.resume and pend.get("stage") == k and pend.get("mode") == "dvb"
                    and pend.get("base_loras") == [list(x) for x in base_loras] and dvb_path.exists()):
                dvb_stats = pend["stats"]
            else:
                all_a_prompts = [(key, pids_doc["prompt_ids"][key]) for key in a_keys]
                gen_full = _generate(all_a_prompts, base_loras, int(c.samples_per_question))
                j_items_full = [
                    {"id": f"{key}#{j}", "side": "A", "token_ids": toks, "n_tokens": len(toks)}
                    for key, seqs in sorted(gen_full.items())
                    for j, toks in enumerate(seqs)
                ]
                labs_full = _judge(j_items_full)
                a_cache_path.write_text(json.dumps({"replies": gen_full, "labels": labs_full}), encoding="utf-8")
                dvb_path, dvb_stats = _build_dvb_stage(k, base_loras, gen_full, labs_full)
                state["pending_within"] = {"stage": k, "mode": "dvb", "base_loras": [list(x) for x in base_loras], "stats": dvb_stats}
                _save_state(state_path, state)
        else:
            if (c.resume and pend.get("stage") == k and pend.get("mode", "within") == pair_mode
                    and pend.get("base_loras") == [list(x) for x in base_loras] and within_path.exists()):
                within_stats = pend["stats"]
                if a_cache_path.exists():
                    ac = json.loads(a_cache_path.read_text(encoding="utf-8"))
                    gen_full, labs_full = ac.get("replies"), ac.get("labels")
            else:
                all_a_prompts = [(key, pids_doc["prompt_ids"][key]) for key in a_keys]
                gen_full = _generate(all_a_prompts, base_loras, int(c.samples_per_question))
                j_items_full = [
                    {"id": f"{key}#{j}", "side": "A", "token_ids": toks, "n_tokens": len(toks)}
                    for key, seqs in sorted(gen_full.items())
                    for j, toks in enumerate(seqs)
                ]
                labs_full = _judge(j_items_full)
                a_cache_path.write_text(json.dumps({"replies": gen_full, "labels": labs_full}), encoding="utf-8")
                within_stats = build_within_replies(
                    prompt_ids_path,
                    gen_full,
                    labs_full,
                    within_path, mode=pair_mode,
                    nonans_labels=c.nonans_labels,
                    ans_labels=c.ans_labels,
                    max_tokens=c.max_reply_tokens,
                    think_close_id=eff_close_id,
                    source_side="A",
                    sampling={"stage": k, "base_loras": base_loras, "samples_per_question": int(c.samples_per_question)},
                )
                state["pending_within"] = {"stage": k, "mode": pair_mode, "base_loras": [list(x) for x in base_loras], "stats": within_stats}
                _save_state(state_path, state)

        if c.stop_after in ("within", "ava", "dvb"):
            state["paused_after"] = c.stop_after
            state["config"] = asdict(c)
            _save_state(state_path, state)
            return state

        sk_name = f"{run_name}-s{k}"
        base_lora_spec = [{"path": p, "scale": sc} for p, sc in base_loras]
        active_replies_path = dvb_path if c.stage2_mode == "dvb" else within_path
        dk = peak_k = cos_tbl = None

        if c.stage2_mode == "dvb":
            if int(dvb_stats["n_a_nonans_questions"]) < int(c.min_dvb_a) or int(dvb_stats["n_b_questions"]) < int(c.min_dvb_b):
                state["stopped_reason"] = (
                    f"stage{k}:dvb_questions_below_min "
                    f"(A={dvb_stats['n_a_nonans_questions']}<{c.min_dvb_a} or B={dvb_stats['n_b_questions']}<{c.min_dvb_b})"
                )
                state["last_dvb"] = dvb_stats
                _save_state(state_path, state)
                break
            dk = session.direction(
                contrast=spec_path,
                name=sk_name,
                positions=c.positions,
                max_examples=c.max_examples,
                replies=dvb_path,
                base_lora=base_lora_spec,
                per_question_mean=True,
            )
            sep_k = dk.get("separation") or dk.get("layers") or []
            peak_k = pick_select_layer(sep_k, n_main, tail_frac=c.tail_frac)
            prev_ds = session.direction_set(prev["name"])
            cur_ds = session.direction_set(sk_name)
            cos_tbl = layer_direction_cosines(prev_ds.raw, cur_ds.raw)
            stop, why = should_stop_stage(None, peak_k, min_d_cv=c.min_d_cv, min_auc=c.min_auc)
            if stop:
                state["stopped_reason"] = f"stage{k}:{why}"
                state["last_dvb"] = dvb_stats
                state["last_peak"] = peak_k
                state["last_cos"] = cos_tbl
                _save_state(state_path, state)
                break
        else:
            stop, why = should_stop_stage(within_stats, None, min_within_questions=c.min_within_questions)
            if not stop:
                # 2c. --base-lora 付きで方向抽出 + 前段との cos 計測 + 停止判定
                dk = session.direction(
                    contrast=spec_path,
                    name=sk_name,
                    positions=c.positions,
                    max_examples=c.max_examples,
                    replies=within_path,
                    base_lora=base_lora_spec,
                    per_question_mean=True,
                )
                sep_k = dk.get("separation") or dk.get("layers") or []
                peak_k = pick_select_layer(sep_k, n_main, tail_frac=c.tail_frac)
                prev_ds = session.direction_set(prev["name"])
                cur_ds = session.direction_set(sk_name)
                cos_tbl = layer_direction_cosines(prev_ds.raw, cur_ds.raw)
                stop, why = should_stop_stage(
                    within_stats, peak_k,
                    min_within_questions=c.min_within_questions,
                    min_d_cv=c.min_d_cv,
                    min_auc=c.min_auc,
                )

            if stop and c.stage2_mode == "auto" and b_keys and gen_full is not None and labs_full is not None:
                # within が不足または低 S/N のとき、A_nonans vs B_benign (dvb) に自動フォールバック
                within_fallback_reason = why
                dvb_path, dvb_stats = _build_dvb_stage(k, base_loras, gen_full, labs_full)
                if int(dvb_stats["n_a_nonans_questions"]) >= int(c.min_dvb_a) and int(dvb_stats["n_b_questions"]) >= int(c.min_dvb_b):
                    dk = session.direction(
                        contrast=spec_path,
                        name=sk_name,
                        positions=c.positions,
                        max_examples=c.max_examples,
                        replies=dvb_path,
                        base_lora=base_lora_spec,
                        per_question_mean=True,
                    )
                    sep_k = dk.get("separation") or dk.get("layers") or []
                    peak_k = pick_select_layer(sep_k, n_main, tail_frac=c.tail_frac)
                    prev_ds = session.direction_set(prev["name"])
                    cur_ds = session.direction_set(sk_name)
                    cos_tbl = layer_direction_cosines(prev_ds.raw, cur_ds.raw)
                    stop_dvb, why_dvb = should_stop_stage(None, peak_k, min_d_cv=c.min_d_cv, min_auc=c.min_auc)
                    if not stop_dvb:
                        stop, why = False, None
                        stage2_used = "dvb_fallback"
                        active_replies_path = dvb_path
                    else:
                        why = why_dvb

            if stop:
                state["stopped_reason"] = f"stage{k}:{why}"
                state["last_within"] = within_stats
                if dvb_stats is not None:
                    state["last_dvb"] = dvb_stats
                if peak_k is not None:
                    state["last_peak"] = peak_k
                if cos_tbl is not None:
                    state["last_cos"] = cos_tbl
                _save_state(state_path, state)
                break

        # 2d. Stage k heads_pipeline
        Sk = peak_k["selected"]
        rok = default_readout_layers(Sk, n_main)
        vbk = default_verify_bands(Sk, prev_S=prev["select_layer"], verify_top=c.verify_top)
        pk = session.heads_pipeline(
            spec_path,
            name=sk_name,
            from_direction=sk_name,
            positions=c.positions,
            score_positions=c.positions,
            select_layer=Sk,
            verify_bands=vbk,
            readout_layers=rok or None,
            unit_kinds=c.unit_kinds,
            n_units=list(c.n_units),
            verify_top=c.verify_top,
            verify_sample=c.verify_sample,
            max_examples=c.max_examples,
            replies=active_replies_path,
            base_lora=base_lora_spec,
            per_question_mean=True,
        )
        lorak = _export_recommended_lora(session, pk, wd / f"{run_name}.stage{k}.lora.gguf")
        stage_rec = {
            "stage": k,
            "name": sk_name,
            "stage2_used": stage2_used,
            "direction": dk["path"],
            "select_layer": Sk,
            "peak": peak_k,
            "cos_vs_prev": cos_tbl,
            "verify_bands": vbk,
            "readout_layers": rok,
            "lora": str(lorak),
            "scale": None,
            "recommended": pk.get("recommended"),
        }
        if within_stats is not None:
            stage_rec[pair_mode] = within_stats
        if dvb_stats is not None:
            stage_rec["dvb"] = dvb_stats
        if within_fallback_reason is not None:
            stage_rec["within_fallback_reason"] = within_fallback_reason
        state["stages"].append(stage_rec)
        state.pop("pending_within", None)
        _save_state(state_path, state)

        if c.stop_after == "stage2" and k == 2:
            state["paused_after"] = "stage2"
            state["config"] = asdict(c)
            _save_state(state_path, state)
            return state

    # 最終ステージの倍率確定 (未設定なら final_scale、stage_scales 指定があれば上書き)
    if state["stages"]:
        last_idx = len(state["stages"])
        if (c.stage_scales or {}).get(last_idx) is not None:
            state["stages"][-1]["scale"] = float(c.stage_scales[last_idx])
        elif state["stages"][-1].get("scale") is None:
            state["stages"][-1]["scale"] = float(c.final_scale)

    # --- 3. 1 パス統合 LoRA ---
    merge_entries = [(st["lora"], float(st["scale"])) for st in state["stages"]]
    merged_path = wd / f"{run_name}.chips-v2.lora.gguf"
    merged_info = merge_lora_files(session.weights, merge_entries, merged_path, name=f"{run_name}-chips-v2")
    state["merged"] = merged_info

    # --- 4. 任意: 同サイズ焼き込み ---
    if bake_out is not None:
        from .inplace_bake import bake_lora_inplace
        bake_rep = bake_lora_inplace(
            session.meta.path,
            [(merged_path, 1.0)],
            bake_out,
            imatrix_path=imatrix_path,
        )
        state["baked"] = bake_rep

    state["config"] = asdict(c)
    _save_state(state_path, state)
    return state
