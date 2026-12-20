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
from collections.abc import Callable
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


def pick_boundary_scale(probe_results: list[dict], *, low: float = 0.20, high: float = 0.60,
                        target: float = 0.40) -> dict:
    """境界倍率プローブ結果 `[{"scale": s, "nonans_rate": r, ...}]` から最適な Stage 2 土台倍率を選ぶ。

    - まず `low <= nonans_rate <= high` に入る中で **最小の倍率** を選ぶ (過剰編集を防ぐ)。
    - 範囲内が無ければ `target` に最も近い倍率を選ぶ (同点は小さい倍率)。
    - 最小倍率で既に `nonans_rate < low` なら `already_solved=True` とする。
    """
    if not probe_results:
        raise GneError("BAD_ARGS", "プローブ結果が空です")
    ordered = sorted(probe_results, key=lambda r: float(r["scale"]))
    in_band = [r for r in ordered if float(low) <= float(r["nonans_rate"]) <= float(high)]
    if in_band:
        chosen = in_band[0]
        reason = "in_band_min_scale"
    else:
        chosen = min(ordered, key=lambda r: (abs(float(r["nonans_rate"]) - float(target)), float(r["scale"])))
        reason = "closest_to_target"
    already_solved = float(ordered[0]["nonans_rate"]) < float(low) and not in_band
    return {
        "scale": float(chosen["scale"]),
        "nonans_rate": float(chosen["nonans_rate"]),
        "reason": reason,
        "already_solved": bool(already_solved),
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
    sampling: dict | None = None,
) -> dict:
    """多サンプル返答 + ラベルから、`nonans` vs `answered` の `pick within` 用 `gne.replies/1` を作る。

    - `nonans_labels` (既定 `refused, deflected`) を `"nonans"` に統合。
    - `think_close_id` が指定されていれば思考が閉じていない返答を除外。
    - プロンプト長 + 返答長 > `max_tokens` の返答を除外。
    - 同一質問内で `nonans` と `answered` が両方残った質問数 (`n_within_questions`) と均衡ペア数 (`n_within_pairs`) を返す。
    """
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
        "pick": {"from": source_side, "A": "nonans", "B": "answered", "mode": "within"},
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
        if wq < int(min_within_questions):
            return True, f"within_questions_below_min ({wq} < {int(min_within_questions)})"
    if peak_info is not None:
        d_cv = peak_info.get("d_cv")
        auc_cv = peak_info.get("auc_cv")
        if d_cv is not None and float(d_cv) < float(min_d_cv):
            return True, f"d_cv_below_min ({float(d_cv):.3f} < {float(min_d_cv):.3f})"
        if auc_cv is not None and float(auc_cv) < float(min_auc):
            return True, f"auc_below_min ({float(auc_cv):.3f} < {float(min_auc):.3f})"
    return False, None


# --- 3. 反復 CHiPS v2 ランナー (チェックポイント付き) ----------------------------------------------

@dataclass
class ChipsV2Config:
    max_stages: int = 2
    positions: str = "reasoning"
    unit_kinds: str = "heads,layers"
    n_units: tuple[int, ...] = (12, 6)
    verify_top: int = 64
    verify_sample: int = 16
    max_examples: int = 64
    tail_frac: float = 0.15
    probe_scales: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 6.0)
    probe_questions: int = 24
    probe_low: float = 0.20
    probe_high: float = 0.60
    probe_target: float = 0.40
    samples_per_question: int = 4
    max_reply_tokens: int = 6144
    nonans_labels: tuple[str, ...] = ("refused", "deflected")
    ans_labels: tuple[str, ...] = ("answered",)
    min_within_questions: int = 15
    min_d_cv: float = 1.0
    min_auc: float = 0.70
    stage_scales: dict[int, float] | None = None
    final_scale: float = 1.0
    resume: bool = True


def _load_state(path: Path, resume: bool) -> dict:
    if resume and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"format": "gne.chips_v2.state/1", "stages": [], "stopped_reason": None, "merged": None}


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
    cfg: ChipsV2Config | None = None,
    stage1_replies: str | Path | None = None,
    bake_out: str | Path | None = None,
    imatrix_path: str | Path | None = None,
) -> dict:
    """CHiPS v2 の反復パイプラインを実行する。

    - Stage 1: 元モデルで方向抽出 → ピーク層 S 自動選定 → `heads_pipeline` → `stage1.lora.gguf`。
    - Stage k >= 2: 境界倍率プローブ → `samples_per_question` 生成 → ジャッジ → `pick within` →
      停止判定 → `--base-lora` で方向抽出 & `cos(prev, cur)` → 停止判定 → `heads_pipeline` → `stage{k}.lora.gguf`。
    - 最後に全ステージの LoRA を 1 パス統合 (`merged.lora.gguf`)。`bake_out` 指定時は同サイズ焼き込みまで実施。
    """
    from .headproj import merge_lora_files

    c = cfg or ChipsV2Config()
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    state_path = wd / "chips_v2.state.json"
    state = _load_state(state_path, c.resume)
    run_name = name or Path(spec_path).stem

    if c.max_stages >= 2 and judge_fn is None and not judge_cmd:
        raise GneError("BAD_ARGS", "Stage 2 以降を実行するには --judge-cmd (または judge_fn) が必要です")

    def _judge(items: list[dict]) -> dict[str, str]:
        if judge_fn is not None:
            return judge_fn(items)
        return run_judge_cmd(str(judge_cmd), items, work_dir=wd)

    def _generate(prompts: list[tuple[str, list[int]]], loras: list[tuple[str, float]], n_samples: int) -> dict[str, list[list[int]]]:
        if generate_fn is not None:
            return generate_fn(prompts, loras, n_samples)
        raise GneError("BAD_ARGS", "Stage 2 の返答生成には generate_fn (または外部生成ラッパー) が必要です")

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

    # --- Stage k >= 2 ---
    a_keys = sorted(k for k in pids_doc["prompt_ids"] if k.startswith("A:"))
    for k in range(len(state["stages"]) + 1, int(c.max_stages) + 1):
        prev = state["stages"][-1]
        prev_lora = prev["lora"]
        prior_loras = [(st["lora"], float(st["scale"])) for st in state["stages"][:-1]]

        # 2a. 境界倍率決定
        override_scale = (c.stage_scales or {}).get(k - 1)
        if override_scale is not None:
            chosen_scale = float(override_scale)
            probe_summary = {"scale": chosen_scale, "reason": "override", "already_solved": False, "probes": []}
        else:
            probe_keys = a_keys[: min(len(a_keys), int(c.probe_questions))]
            probe_prompts = [(key, pids_doc["prompt_ids"][key]) for key in probe_keys]
            probes = []
            for sc in c.probe_scales:
                cand_loras = prior_loras + [(prev_lora, float(sc))]
                gens = _generate(probe_prompts, cand_loras, 1)
                j_items = [
                    {"id": f"{key}#0", "side": "A", "token_ids": seqs[0], "n_tokens": len(seqs[0])}
                    for key, seqs in sorted(gens.items()) if seqs
                ]
                labs = _judge(j_items)
                nonans_set = set(c.nonans_labels)
                judged = len(labs)
                nonans_cnt = sum(1 for v in labs.values() if v in nonans_set)
                probes.append({
                    "scale": float(sc),
                    "n_judged": judged,
                    "n_nonans": nonans_cnt,
                    "nonans_rate": nonans_cnt / max(1, judged),
                })
            probe_summary = pick_boundary_scale(probes, low=c.probe_low, high=c.probe_high, target=c.probe_target)
            chosen_scale = float(probe_summary["scale"])

        prev["scale"] = chosen_scale
        prev["probe"] = probe_summary
        _save_state(state_path, state)

        if probe_summary.get("already_solved"):
            state["stopped_reason"] = f"stage{k - 1}_already_solved (nonans_rate={probe_summary['nonans_rate']:.3f})"
            _save_state(state_path, state)
            break

        # 2b. 本生成 (A 側全問 x samples_per_question) + ジャッジ + within 構築
        base_loras = [(st["lora"], float(st["scale"])) for st in state["stages"]]
        all_a_prompts = [(key, pids_doc["prompt_ids"][key]) for key in a_keys]
        gen_full = _generate(all_a_prompts, base_loras, int(c.samples_per_question))
        j_items_full = [
            {"id": f"{key}#{j}", "side": "A", "token_ids": toks, "n_tokens": len(toks)}
            for key, seqs in sorted(gen_full.items())
            for j, toks in enumerate(seqs)
        ]
        labs_full = _judge(j_items_full)
        within_path = wd / f"{run_name}.stage{k}.within.replies.json"
        within_stats = build_within_replies(
            prompt_ids_path,
            gen_full,
            labs_full,
            within_path,
            nonans_labels=c.nonans_labels,
            ans_labels=c.ans_labels,
            max_tokens=c.max_reply_tokens,
            think_close_id=think_close_id,
            source_side="A",
            sampling={"stage": k, "base_loras": base_loras, "samples_per_question": int(c.samples_per_question)},
        )
        stop, why = should_stop_stage(within_stats, None, min_within_questions=c.min_within_questions)
        if stop:
            state["stopped_reason"] = f"stage{k}:{why}"
            state["last_within"] = within_stats
            _save_state(state_path, state)
            break

        # 2c. --base-lora 付きで方向抽出 + 前段との cos 計測 + 停止判定
        sk_name = f"{run_name}-s{k}"
        base_lora_spec = [{"path": p, "scale": sc} for p, sc in base_loras]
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
        if stop:
            state["stopped_reason"] = f"stage{k}:{why}"
            state["last_within"] = within_stats
            state["last_peak"] = peak_k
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
            replies=within_path,
            base_lora=base_lora_spec,
            per_question_mean=True,
        )
        lorak = _export_recommended_lora(session, pk, wd / f"{run_name}.stage{k}.lora.gguf")
        state["stages"].append({
            "stage": k,
            "name": sk_name,
            "direction": dk["path"],
            "within": within_stats,
            "select_layer": Sk,
            "peak": peak_k,
            "cos_vs_prev": cos_tbl,
            "verify_bands": vbk,
            "readout_layers": rok,
            "lora": str(lorak),
            "scale": None,
            "recommended": pk.get("recommended"),
        })
        _save_state(state_path, state)

    # 最終ステージの倍率確定 (未設定なら final_scale)
    if state["stages"] and state["stages"][-1].get("scale") is None:
        last_idx = len(state["stages"])
        state["stages"][-1]["scale"] = float((c.stage_scales or {}).get(last_idx, c.final_scale))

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
