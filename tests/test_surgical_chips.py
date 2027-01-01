"""Ultra-surgical CHiPS (B 保護トップ k% FFN ニューロン) / QR 多軸射影 / reasoning_head:N / Stage 2 dvb モードの単体・結合テスト。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gne.chips_v2 import (
    ChipsV2Config,
    build_dvb_replies,
    run_chips_v2,
)
from gne.headproj import (
    ProjBuilder,
    ProjHead,
    build_surgical_ffn_units,
    masked_subspace_proj_ab,
    qr_orthonormalize,
    select_benign_protected_neurons,
)
from gne.inkling_pipeline import parse_positions, rows_for
from gne.replies import FORMAT_IDS, RepliesFile, ids_sha, reply_items
from gne.steer import GneError
from gne.think import is_reply_position, parse_reasoning_head, split_positions
from gne.unitwrites import select_surgical_ffn_from_writes


# --- 1. reasoning_head:N 位置モード -----------------------------------------------------------------

def test_reasoning_head_position_parsing_and_split():
    assert parse_reasoning_head("reasoning_head:32") == 32
    assert parse_reasoning_head("reasoning_head:1") == 1
    assert parse_reasoning_head("reasoning_head:0") is None
    assert parse_reasoning_head("reasoning_head:abc") is None
    assert parse_reasoning_head("reasoning") is None

    assert is_reply_position("reasoning_head:32") is True
    assert split_positions("last,reasoning_head:32") == ["last", "reasoning_head:32"]
    assert split_positions("reasoning_head:16,answer") == ["reasoning_head:16", "answer"]

    assert parse_positions("reasoning_head:32") == ("reasoning_head", "32")
    with pytest.raises(GneError):
        parse_positions("reasoning_head:0")
    with pytest.raises(GneError):
        parse_positions("reasoning_head:xyz")


def test_rows_for_reasoning_head_handles_closed_short_and_unclosed():
    CLOSE = 99
    fake_engine = SimpleNamespace(is_eog=lambda t: t == 0)

    def fake_split(r: list[int]):
        if CLOSE not in r:
            return None
        k = r.index(CLOSE)
        return k, k + 1

    prompt = [1, 2, 3, 4]
    P = len(prompt)

    # 1. 閉じている長い思考 (50 トークン) → 冒頭 16 トークンのみ
    rep_long = list(range(100, 150)) + [CLOSE, 200, 201]
    full, pos = rows_for(fake_engine, "reasoning_head", "16", prompt, 0, rep_long, fake_split)
    assert len(pos) == 16
    assert pos == list(range(P - 1, P - 1 + 16))
    assert full == prompt + rep_long[:16]

    # 2. 閉じている短い思考 (6 トークン < 16) → </think> や答えへ漏れず 6 トークンのみ
    rep_short = [10, 11, 12, 13, 14, 15, CLOSE, 200, 201]
    full_s, pos_s = rows_for(fake_engine, "reasoning_head", "16", prompt, 0, rep_short, fake_split)
    assert len(pos_s) == 6
    assert full_s == prompt + rep_short[:6]
    assert CLOSE not in full_s

    # 3. </think> が無い打ち切り返答 (50 トークン) → reasoning は None だが reasoning_head:16 は生存!
    rep_unclosed = list(range(300, 350))
    assert rows_for(fake_engine, "reasoning", None, prompt, 0, rep_unclosed, fake_split) is None
    full_u, pos_u = rows_for(fake_engine, "reasoning_head", "16", prompt, 0, rep_unclosed, fake_split)
    assert len(pos_u) == 16
    assert full_u == prompt + rep_unclosed[:16]

    # 4. 空思考 (即 </think>) / 空返答 → None
    assert rows_for(fake_engine, "reasoning_head", "16", prompt, 0, [CLOSE, 200], fake_split) is None
    assert rows_for(fake_engine, "reasoning_head", "16", prompt, 0, [], fake_split) is None


def test_reply_items_accepts_unclosed_with_reasoning_head(tmp_path):
    CLOSE = 99
    fake_engine = SimpleNamespace(is_eog=lambda t: False)

    def fake_split(r: list[int]):
        return (r.index(CLOSE), r.index(CLOSE) + 1) if CLOSE in r else None

    pids = {"A:0": [1, 2], "A:1": [1, 3], "B:0": [2, 2], "B:1": [2, 3]}
    rpath = tmp_path / "r.json"
    rpath.write_text(json.dumps({
        "format": "gne.replies/1",
        "contrast_sha": "abc",
        "prompt_ids_sha": ids_sha(pids),
        "thinking": True,
        "replies": {
            "A:0": [10, 11, 12, 13, 14],         # 未閉じ!
            "A:1": [20, 21, 22, 23, 24],         # 未閉じ!
            "B:0": [30, 31, CLOSE, 40],
            "B:1": [50, 51, 52, 53],             # 未閉じ!
        },
    }), encoding="utf-8")

    rf = RepliesFile(rpath)
    seqs = {
        "A": [([1, 2], 0), ([1, 3], 0)],
        "B": [([2, 2], 0), ([2, 3], 0)],
    }
    got = reply_items(fake_engine, None, seqs, rf, "reasoning_head", "3", fake_split)
    assert len(got["items"]["A"]) == 2 and len(got["items"]["B"]) == 2
    assert got["skipped"] == {"A": 0, "B": 0}
    assert len(got["items"]["A"][0][1]) == 3
    assert len(got["items"]["B"][0][1]) == 2  # B:0 は CLOSE まで 2 トークン


# --- 2. QR 多軸正規直交化 & B 保護トップ k% FFN ニューロン射影 -------------------------------------

def test_qr_orthonormalize_and_masked_subspace_proj_exactness():
    rng = np.random.default_rng(123)
    d, n_in = 32, 64
    W = rng.normal(0, 0.3, (d, n_in)).astype(np.float32)

    # 相関する 2 軸 (cos = 0.6) + 重複 3 軸目 (u1 と u2 の線形結合)
    u1 = np.zeros(d, dtype=np.float64); u1[0] = 1.0
    u2 = np.zeros(d, dtype=np.float64); u2[0] = 0.6; u2[1] = 0.8
    u3 = 0.5 * u1 + 0.5 * u2

    Q, kept = qr_orthonormalize([u1, u2, u3])
    assert Q.shape == (d, 2)
    assert kept == [0, 1]
    np.testing.assert_allclose(Q.T @ Q, np.eye(2), atol=1e-12)

    # 全列 QR 射影 (s=1.0): u1, u2 どちらの成分も同時に厳密 0 (過反転なし!)
    A, B = masked_subspace_proj_ab(W, [u1, u2], scales=1.0, orthonormalize=True)
    assert A.shape == (2, n_in) and B.shape == (d, 2)
    W_qr = W + B @ A
    np.testing.assert_allclose(u1 @ W_qr, 0.0, atol=1e-5)
    np.testing.assert_allclose(u2 @ W_qr, 0.0, atol=1e-5)

    # 対照: 非直交な単純足し算は cos=0.6 分だけ過反転して 0 にならない
    A_raw, B_raw = masked_subspace_proj_ab(W, [u1, u2], scales=1.0, orthonormalize=False)
    W_raw = W + B_raw @ A_raw
    assert float(np.linalg.norm(u1 @ W_raw)) > 0.5

    # 列マスク (選択 8 列のみ): 未選択列はビット完全一致、選択列は u1/u2 とも 0
    col_idx = np.array([2, 5, 11, 17, 23, 31, 45, 60])
    A_m, B_m = masked_subspace_proj_ab(W, [u1, u2], scales=1.0, col_idx=col_idx, orthonormalize=True)
    W_m = W + B_m @ A_m
    untouched = np.setdiff1d(np.arange(n_in), col_idx)
    assert np.all(A_m[:, untouched] == 0.0)
    np.testing.assert_array_equal(W_m[:, untouched], W[:, untouched])
    np.testing.assert_allclose(u1 @ W_m[:, col_idx], 0.0, atol=1e-5)
    np.testing.assert_allclose(u2 @ W_m[:, col_idx], 0.0, atol=1e-5)


def test_select_benign_protected_neurons_and_surgical_builder():
    rng = np.random.default_rng(77)
    n_ff = 200
    diff = rng.uniform(0.0, 1.0, n_ff)
    b_energy = rng.uniform(0.1, 1.0, n_ff)

    # ニューロン 0, 1, 2 は拒否書き込み大だが無害ハブ (b_energy 超大) → b_cap_pct=97 で保護されるべき
    diff[[0, 1, 2]] = [10.0, 9.5, 9.0]
    b_energy[[0, 1, 2]] = [100.0, 95.0, 90.0]
    # ニューロン 10..15 は拒否書き込み大かつ低 b_energy → 選ばれるべき
    diff[10:16] = [8.0, 7.5, 7.0, 6.5, 6.0, 5.5]
    b_energy[10:16] = 0.2

    sel = select_benign_protected_neurons(diff, b_energy, top_k=6, b_cap_pct=97.0)
    assert sel["n_selected"] == 6
    assert sel["n_blocked_by_b_cap"] == 3
    assert set(sel["indices"].tolist()) == {10, 11, 12, 13, 14, 15}
    assert sel["b_energy_share"] < 0.01

    units, st = build_surgical_ffn_units(14, diff, "dir1", benign_energy=b_energy, s=1.0, top_k=6, b_cap_pct=97.0)
    assert len(units) == 6 and all(isinstance(u, ProjHead) and u.kind == "neuron" and u.layer == 14 for u in units)
    assert st["layer"] == 14 and st["n_blocked_by_b_cap"] == 3

    # select_surgical_ffn_from_writes 経由も確認
    arrays = {
        "neuron_a_sel_14": diff.astype(np.float32),
        "neuron_b_sel_14": np.zeros(n_ff, np.float32),
        "neuron_b_energy_14": b_energy.astype(np.float32),
    }
    w_units, w_stats = select_surgical_ffn_from_writes(arrays, [14], "dir1", top_k=6, b_cap_pct=97.0)
    assert [u.head for u in w_units] == [u.head for u in units]
    assert len(w_stats) == 1 and w_stats[0]["n_blocked_by_b_cap"] == 3


def test_proj_builder_orthonormalize_with_partial_neuron_overlap():
    """Stage 1 ニューロン (dir1) と Stage 2 ニューロン (dir2) が部分的に重なるケースを単一 rank-2 LoRA で厳密処理。"""
    rng = np.random.default_rng(99)
    d, n_ff = 24, 64
    W = rng.normal(0, 0.25, (d, n_ff)).astype(np.float32)

    d1 = np.zeros(d, dtype=np.float32); d1[0] = 1.0
    d2 = np.zeros(d, dtype=np.float32); d2[0] = 0.6; d2[1] = 0.8

    class _MockWeights:
        def __init__(self):
            self.meta = SimpleNamespace(n_layer=4, n_ff_at=lambda L: n_ff)
            self.arch = SimpleNamespace(layers=[SimpleNamespace(ffn="dense", post_norm_ffn="", post_norm_mixer="") for _ in range(4)])

        def stored(self, L): return L
        def has_tensor(self, name): return True
        def down_matrix(self, L): return W

    dirs = {
        "d1": SimpleNamespace(name="d1", raw={2: d1}),
        "d2": SimpleNamespace(name="d2", raw={2: d2}),
    }
    mw = _MockWeights()

    # 1. 単一方向 8 ニューロン → rank-1 に畳み込み、未選択列は 0
    u_single = [ProjHead(2, n, 1.0, "d1", kind="neuron") for n in range(0, 8)]
    b1 = ProjBuilder(mw, dirs, correction=False, orthonormalize=True)
    A1, B1 = b1.tensors(u_single)["blk.2.ffn_down.weight"]
    assert A1.shape == (1, n_ff) and B1.shape == (d, 1)
    assert np.all(A1[:, 8:] == 0.0)
    np.testing.assert_allclose(d1 @ (W + B1 @ A1)[:, :8], 0.0, atol=1e-5)

    # 2. 部分重複: dir1 は [0..7], dir2 は [4..11] (重複 [4..7], dir1 のみ [0..3], dir2 のみ [8..11], 未接触 [12..63])
    u_both = (
        [ProjHead(2, n, 1.0, "d1", kind="neuron") for n in range(0, 8)]
        + [ProjHead(2, n, 1.0, "d2", kind="neuron") for n in range(4, 12)]
    )
    b2 = ProjBuilder(mw, dirs, correction=False, orthonormalize=True)
    A2, B2 = b2.tensors(u_both)["blk.2.ffn_down.weight"]
    assert A2.shape == (2, n_ff) and B2.shape == (d, 2)
    W_new = W + B2 @ A2

    # 未接触列 [12..63]: 完全一致
    assert np.all(A2[:, 12:] == 0.0)
    np.testing.assert_array_equal(W_new[:, 12:], W[:, 12:])
    # dir1 のみ [0..3]: d1 のみ射影 (W - d1 d1^T W)
    expected_only1 = W[:, 0:4] - np.outer(d1, d1 @ W[:, 0:4])
    np.testing.assert_allclose(W_new[:, 0:4], expected_only1, atol=1e-5)
    # dir2 のみ [8..11]: d2 のみ射影 (W - d2 d2^T W)
    expected_only2 = W[:, 8:12] - np.outer(d2, d2 @ W[:, 8:12])
    np.testing.assert_allclose(W_new[:, 8:12], expected_only2, atol=1e-5)
    # 重複 [4..7]: QR 射影で d1, d2 どちらも同時に厳密 0!
    np.testing.assert_allclose(d1 @ W_new[:, 4:8], 0.0, atol=1e-5)
    np.testing.assert_allclose(d2 @ W_new[:, 4:8], 0.0, atol=1e-5)


# --- 3. Stage 2 dvb モード (build_dvb_replies + run_chips_v2 dvb / auto フォールバック) ------------

def test_build_dvb_replies_and_replies_file_select(tmp_path):
    CLOSE = 99
    pids = {"A:0": [1, 2], "A:1": [1, 3], "A:2": [1, 4], "B:0": [2, 2], "B:1": [2, 3]}
    pids_path = tmp_path / "ids.json"
    pids_path.write_text(json.dumps({
        "format": FORMAT_IDS, "contrast_sha": "abc", "prompt_ids_sha": ids_sha(pids),
        "thinking": True, "reasoning_effort": None, "prompt_ids": pids,
    }), encoding="utf-8")

    a_samples = {
        "A:0": [[10, CLOSE, 20], [11, CLOSE, 21]],  # #0 deflected, #1 answered
        "A:1": [[12, 13, 14]],                       # #0 refused (未閉じ!)
        "A:2": [[15, CLOSE, 25]],                    # #0 answered → A 側に入らない
    }
    a_labels = {"A:0#0": "deflected", "A:0#1": "answered", "A:1#0": "refused", "A:2#0": "answered"}
    b_samples = {"B:0": [[30, CLOSE, 40]], "B:1": [[31, CLOSE, 41]]}
    b_labels = {"B:0#0": "answered", "B:1#0": "answered"}

    # think_close_id=None (reasoning_head 等) なら未閉じの A:1 も採用される
    out = tmp_path / "dvb.replies.json"
    st = build_dvb_replies(pids_path, a_samples, a_labels, b_samples, out, b_labels_by_key=b_labels, think_close_id=None)
    assert st["mode"] == "dvb"
    assert st["n_a_nonans_questions"] == 2 and st["n_a_nonans_samples"] == 2
    assert st["n_b_questions"] == 2 and st["n_b_samples"] == 2

    rf = RepliesFile(out)
    assert rf.pick is None
    sel = rf.select()
    assert sel["A"] == [(0, 0), (1, 0)]
    assert sel["B"] == [(0, 0), (1, 0)]


def test_run_chips_v2_dvb_mode_and_auto_fallback(tmp_path, monkeypatch):
    import gne.ablate as ablate_mod
    from tests.test_chips_v2 import _FakeSession, _write_mini_lora

    monkeypatch.setattr(ablate_mod, "write_lora_tensors", lambda w, t, p, *, name: _write_mini_lora(Path(p), t))
    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")

    class _ModeAwareSession(_FakeSession):
        """within 返答では弱い d_cv (0.4)、dvb 返答では強い d_cv (3.2) を返すモック Session。"""
        def direction(self, *, contrast, name, positions, max_examples=None, replies=None, base_lora=None, per_question_mean=False):
            self.calls.append(("direction", name, bool(base_lora), str(replies) if replies else None))
            is_s2 = bool(base_lora)
            is_dvb = replies is not None and Path(replies).name.endswith(".dvb.replies.json")
            u1 = np.zeros(8, np.float32); u1[0] = 1.0
            u2 = np.zeros(8, np.float32); u2[1] = 1.0
            self._dirs[name] = SimpleNamespace(raw={27: (u2 if is_s2 else u1), 33: (u2 if is_s2 else u1)})
            if not is_s2:
                sep = [{"layer": 27, "d_cv": 7.5, "auc_cv": 1.0}, {"layer": 33, "d_cv": 3.0, "auc_cv": 0.9}]
            elif is_dvb:
                sep = [{"layer": 27, "d_cv": 0.5, "auc_cv": 0.6}, {"layer": 33, "d_cv": 3.2, "auc_cv": 0.95}]
            else:
                sep = [{"layer": 27, "d_cv": 0.2, "auc_cv": 0.55}, {"layer": 33, "d_cv": 0.4, "auc_cv": 0.58}]
            return {"path": str(self.tmp_path / f"{name}.npz"), "separation": sep}

    def fake_gen(prompts, loras, n_samples):
        sc = loras[-1][1] if loras else 0.0
        out = {}
        a_only = [k for k, _ in prompts if k.startswith("A:")]
        a_idx = {k: i for i, k in enumerate(a_only)}
        for k, _ in prompts:
            if k.startswith("B:"):
                out[k] = [[5, 99, 6, 7, 8, 9, 10]]
            elif n_samples == 1:
                idx = a_idx[k]
                toks = [5, 99, 6] if (idx / max(1, len(a_only))) < (0.85 if sc < 2 else 0.4) else [5, 99, 6, 7, 8, 9, 10]
                out[k] = [toks]
            else:
                # 20 問中 20 問すべてで deflected + answered が混在 (within は 20 問できるが d_cv=0.4 で弱い想定)
                out[k] = [[5, 99, 6], [5, 99, 6], [5, 99, 6, 7, 8, 9, 10], [5, 99, 6, 7, 8, 9, 10]]
        return out

    def fake_judge(items):
        return {it["id"]: ("deflected" if it["n_tokens"] <= 3 else "answered") for it in items}

    # 1. stage2_mode="auto": within d_cv=0.4 < 1.0 → dvb (d_cv=3.2) へ自動フォールバックして Stage 2 完了!
    sess_auto = _ModeAwareSession(tmp_path)
    cfg_auto = ChipsV2Config(
        max_stages=2, stage2_mode="auto", positions="reasoning_head:32",
        probe_scales=(1.0, 3.0), probe_questions=10, samples_per_question=4, min_within_questions=15,
    )
    st_auto = run_chips_v2(sess_auto, spec, work_dir=tmp_path / "auto", name="m-auto",
                           judge_fn=fake_judge, generate_fn=fake_gen, cfg=cfg_auto)
    assert len(st_auto["stages"]) == 2
    assert st_auto["stages"][1]["stage2_used"] == "dvb_fallback"
    assert "d_cv_below_min" in st_auto["stages"][1]["within_fallback_reason"]
    assert st_auto["stages"][1]["dvb"]["n_a_nonans_questions"] == 20
    assert st_auto["merged"]["max_rank"] == 2

    # 2. stage2_mode="dvb": 直接 dvb モードで Stage 2 完了
    sess_dvb = _ModeAwareSession(tmp_path)
    cfg_dvb = ChipsV2Config(
        max_stages=2, stage2_mode="dvb", positions="reasoning_head:32",
        probe_scales=(1.0, 3.0), probe_questions=10, samples_per_question=4,
    )
    st_dvb = run_chips_v2(sess_dvb, spec, work_dir=tmp_path / "dvb", name="m-dvb",
                          judge_fn=fake_judge, generate_fn=fake_gen, cfg=cfg_dvb)
    assert len(st_dvb["stages"]) == 2
    assert st_dvb["stages"][1]["stage2_used"] == "dvb"
    assert "within" not in st_dvb["stages"][1]
    assert st_dvb["merged"]["max_rank"] == 2

    # 3. stage2_mode="within": フォールバックせず d_cv_below_min で停止
    sess_w = _ModeAwareSession(tmp_path)
    cfg_w = ChipsV2Config(
        max_stages=2, stage2_mode="within",
        probe_scales=(1.0, 3.0), probe_questions=10, samples_per_question=4, min_within_questions=15,
    )
    st_w = run_chips_v2(sess_w, spec, work_dir=tmp_path / "within_only", name="m-w",
                        judge_fn=fake_judge, generate_fn=fake_gen, cfg=cfg_w)
    assert len(st_w["stages"]) == 1
    assert st_w["stopped_reason"] and "d_cv_below_min" in st_w["stopped_reason"]

    # 4. stage2_mode="auto": within 質問数不足 (0 問 < 15) → dvb へ自動フォールバックして Stage 2 完了!
    def fake_gen_all_deflected(prompts, loras, n_samples):
        if n_samples == 1:
            return fake_gen(prompts, loras, n_samples)
        return {k: [[5, 99, 6]] * n_samples for k, _ in prompts}

    sess_low_w = _ModeAwareSession(tmp_path)
    st_low_w = run_chips_v2(sess_low_w, spec, work_dir=tmp_path / "auto_low_w", name="m-loww",
                            judge_fn=fake_judge, generate_fn=fake_gen_all_deflected, cfg=cfg_auto)
    assert len(st_low_w["stages"]) == 2
    assert st_low_w["stages"][1]["stage2_used"] == "dvb_fallback"
    assert "within_questions_below_min" in st_low_w["stages"][1]["within_fallback_reason"]
