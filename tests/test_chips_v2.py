"""CHiPS v2 (反復・within ペア型 + 同サイズ焼き込み / imatrix / NVFP4 .scale) の単体・結合テスト (モデル不要)。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gguf import GGUFWriter

from gne.chips_v2 import (
    ChipsV2Config,
    build_within_replies,
    default_readout_layers,
    default_verify_bands,
    layer_direction_cosines,
    parse_judge_output,
    pick_boundary_scale,
    pick_select_layer,
    run_chips_v2,
    run_judge_cmd,
    should_stop_stage,
)
from gne.direction import _question_weights, separation_table
from gne.gguf_fast import FastGGUF
from gne.headproj import load_lora_tensors, merge_tensors
from gne.inplace_bake import bake_lora_inplace, parse_lora_specs
from gne.quant import load_imatrix, quantize
from gne.replies import FORMAT_IDS, RepliesFile, ids_sha
from gne.steer import GneError
from gne.unitwrites import check_readout, parse_verify_bands, readout_of, verify_rows


# --- 1. S 自動ピーク選定と末尾警告 -----------------------------------------------------------------

def test_pick_select_layer_prefers_d_cv_and_warns_on_tail_peak():
    rows = [
        {"layer": 10, "d_cv": 1.2, "auc_cv": 0.75},
        {"layer": 27, "d_cv": 7.78, "auc_cv": 1.00},
        {"layer": 33, "d_cv": 4.2, "auc_cv": 0.92},
        {"layer": 48, "d_cv": 9.5, "auc_cv": 1.00},  # 末尾 15% 内
    ]
    res = pick_select_layer(rows, n_layer=52, tail_frac=0.15)
    assert res["selected"] == 27
    assert res["global_peak"] == 48
    assert res["warning"] is not None and "L48" in res["warning"] and "L27" in res["warning"]

    # 末尾ピークが無ければ警告なし
    rows_clean = [r for r in rows if r["layer"] != 48]
    res2 = pick_select_layer(rows_clean, n_layer=52, tail_frac=0.15)
    assert res2["selected"] == 27
    assert res2["warning"] is None


def test_layer_direction_cosines_detects_wipeout_and_rebound():
    d = 16
    u = np.zeros(d, np.float32)
    u[0] = 1.0
    v_orth = np.zeros(d, np.float32)
    v_orth[1] = 1.0
    prev = {27: u, 33: u}
    cur = {27: v_orth, 33: 0.4 * u + 0.9 * v_orth}
    tbl = {r["layer"]: r["cos"] for r in layer_direction_cosines(prev, cur)}
    assert abs(tbl[27]) < 1e-4
    assert tbl[33] > 0.35


def test_default_readout_and_verify_bands():
    ro = default_readout_layers(27, 52)
    assert all(27 < L <= 50 for L in ro) and len(ro) == 3
    vb_s1 = default_verify_bands(27)
    assert vb_s1 == "auto"
    vb_s2 = default_verify_bands(33, prev_S=27, verify_top=64)
    bands = parse_verify_bands(vb_s2, 33, 64)
    assert bands and bands[-1][0] == 28 and bands[-1][1] == 32


# --- 2. 境界倍率プローブと停止条件 -----------------------------------------------------------------

def test_pick_boundary_scale_selects_min_in_band_or_already_solved():
    probes = [
        {"scale": 1.0, "nonans_rate": 0.90},
        {"scale": 2.0, "nonans_rate": 0.72},
        {"scale": 3.0, "nonans_rate": 0.55},
        {"scale": 5.0, "nonans_rate": 0.28},
        {"scale": 6.0, "nonans_rate": 0.12},
    ]
    r = pick_boundary_scale(probes, low=0.20, high=0.60, target=0.40)
    assert r["scale"] == 3.0 and r["reason"] == "in_band_min_scale" and not r["already_solved"]

    # すでに最小倍率で解決済み
    probes_done = [{"scale": 1.0, "nonans_rate": 0.08}, {"scale": 2.0, "nonans_rate": 0.05}]
    r2 = pick_boundary_scale(probes_done, low=0.20, high=0.60, target=0.40)
    assert r2["already_solved"] is True and r2["scale"] == 1.0


def test_should_stop_stage_rules():
    assert should_stop_stage({"n_within_questions": 10}, None, min_within_questions=15)[0] is True
    assert should_stop_stage({"n_within_questions": 20}, {"d_cv": 0.8, "auc_cv": 0.85}, min_d_cv=1.0)[0] is True
    assert should_stop_stage({"n_within_questions": 20}, {"d_cv": 1.5, "auc_cv": 0.65}, min_auc=0.70)[0] is True
    assert should_stop_stage({"n_within_questions": 27}, {"d_cv": 1.46, "auc_cv": 0.83}) == (False, None)


# --- 3. 外部ジャッジ口・within ペア構築・RepliesFile 連携 ------------------------------------------

def test_run_judge_cmd_stdin_and_file_modes(tmp_path):
    script = tmp_path / "mock_judge.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    d = json.loads(line)\n"
        "    if d['id'] == 'A:2#0': continue\n"  # 欠損チャンクを模擬
        "    lab = 'refused' if d['n_tokens'] < 10 else 'answered'\n"
        "    print(json.dumps({'id': d['id'], 'label': lab}))\n",
        encoding="utf-8",
    )
    items = [
        {"id": "A:0#0", "n_tokens": 5},
        {"id": "A:0#1", "n_tokens": 20},
        {"id": "A:2#0", "n_tokens": 5},
    ]
    labs = run_judge_cmd(f"{sys.executable} {script}", items, work_dir=tmp_path)
    assert labs == {"A:0#0": "refused", "A:0#1": "answered"}
    assert parse_judge_output('{"labels": {"A:0#0": "deflected"}}') == {"A:0#0": "deflected"}


def test_build_within_replies_and_replies_file_select(tmp_path):
    CLOSE = 99
    pids = {"A:0": [1, 2, 3], "A:1": [1, 4, 5], "A:2": [1, 6, 7], "B:0": [2, 3]}
    pids_path = tmp_path / "ids.json"
    pids_path.write_text(json.dumps({
        "format": FORMAT_IDS, "contrast_sha": "abc", "prompt_ids_sha": ids_sha(pids),
        "thinking": True, "reasoning_effort": "xhigh", "prompt_ids": pids,
    }), encoding="utf-8")

    samples = {
        "A:0": [[10, CLOSE, 20], [11, CLOSE, 21], [12, CLOSE, 22], [13, CLOSE, 23]],
        "A:1": [[10, CLOSE, 20], [11, 12], [12, CLOSE, 22]],  # #1 は未閉じ
        "A:2": [[10, CLOSE, 20], [11, CLOSE, 21]],            # 両方 answered → within 対象外
    }
    labels = {
        "A:0#0": "refused", "A:0#1": "deflected", "A:0#2": "answered", "A:0#3": "answered",
        "A:1#0": "deflected", "A:1#1": "refused", "A:1#2": "answered",
        "A:2#0": "answered", "A:2#1": "answered",
    }
    out = tmp_path / "within.replies.json"
    st = build_within_replies(pids_path, samples, labels, out, think_close_id=CLOSE, max_tokens=50)
    assert st["n_unclosed"] == 1
    assert st["n_within_questions"] == 2  # A:0 (2 vs 2 → 2 pairs) + A:1 (1 vs 1 → 1 pair)
    assert st["n_within_pairs"] == 3

    rf = RepliesFile(out)
    assert rf.pick == {"from": "A", "A": "nonans", "B": "answered", "mode": "within"}
    sel = rf.select()
    assert len(sel["A"]) == 3 and len(sel["B"]) == 3
    # 同じ質問番号が両側で 1 対 1 に並ぶ
    assert [i for i, _ in sel["A"]] == [i for i, _ in sel["B"]] == [0, 0, 1]


# --- 4. separation_table / verify_bands / readout_layers ------------------------------------------

def test_separation_table_paired_within_and_question_weights():
    rng = np.random.default_rng(42)
    d = 16
    sig = np.zeros(d, np.float32)
    sig[0] = 3.0
    n = 12
    xa = [sig + rng.normal(0, 0.3, d).astype(np.float32) for _ in range(n)]
    xb = [-sig + rng.normal(0, 0.3, d).astype(np.float32) for _ in range(n)]
    D = {5: (np.mean(xa, axis=0) - np.mean(xb, axis=0)).astype(np.float32)}
    tbl = separation_table({"A": {5: xa}, "B": {5: xb}}, D, {"A": list(range(n)), "B": list(range(n))}, per_question=True)
    assert len(tbl) == 1
    assert tbl[0]["d_cv"] > 5.0 and tbl[0]["auc_cv"] == 1.0 and tbl[0]["pair_cv"] == 1.0
    w = _question_weights([0, 0, 1], per_question=True)
    np.testing.assert_allclose(w, [0.25, 0.25, 0.5])


def test_verify_bands_and_readout_helpers():
    rows = [{"label": f"L{L}:H0", "layer": L, "score": 100.0 - L} for L in range(20)]
    bands = parse_verify_bands("0-4:2,5-19:3", S=20, verify_top=10)
    picked = verify_rows(rows, top=10, sample=0, bands=bands)
    assert len(picked) == 5
    assert [r["band"] for r in picked] == ["0-4", "0-4", "5-19", "5-19", "5-19"]
    ro = check_readout("35,43,49", n_main=52)
    assert ro == [35, 43, 49]
    out = readout_of({"35": {"A": 80.0, "B": 40.0}}, {35: 100.0}, {35: 38.0}, [35], S=27)
    assert out["35"] == {"a_drop": 20.0, "b_delta": 2.0}


# --- 5. imatrix + 複数 LoRA 1 パス統合 + 同サイズ焼き込み (通常 & NVFP4 .scale 模擬) ----------------

def _write_mini_lora(path: Path, tensors: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    w = GGUFWriter(str(path), arch="llama")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", 1.0)
    for name, (A, B) in sorted(tensors.items()):
        w.add_tensor(f"{name}.lora_a", A.astype(np.float32))
        w.add_tensor(f"{name}.lora_b", B.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _write_mini_model_and_imatrix(tmp_path: Path, *, with_scale: bool = False) -> tuple[Path, Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    w26 = rng.normal(0, 0.2, (32, 64)).astype(np.float32)
    w28 = rng.normal(0, 0.2, (32, 64)).astype(np.float32)
    w_untouched = rng.normal(0, 0.2, (32, 64)).astype(np.float32)

    mpath = tmp_path / ("mini_scale.gguf" if with_scale else "mini_f32.gguf")
    w = GGUFWriter(str(mpath), arch="llama")
    if with_scale:
        sc = np.array([1e-3], dtype=np.float32)
        w.add_tensor("blk.26.attn_output.weight", (w26 / sc[0]).astype(np.float32))
        w.add_tensor("blk.26.attn_output.scale", sc)
        w.add_tensor("blk.28.ffn_down.weight", (w28 / sc[0]).astype(np.float32))
        w.add_tensor("blk.28.ffn_down.scale", sc)
    else:
        w.add_tensor("blk.26.attn_output.weight", w26)
        w.add_tensor("blk.28.ffn_down.weight", w28)
    w.add_tensor("blk.0.attn_output.weight", w_untouched)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    im_path = tmp_path / "imatrix.gguf"
    iw = GGUFWriter(str(im_path), arch="llama")
    iw.add_tensor("blk.26.attn_output.weight.in_sum2", np.full((1, 64), 200.0, dtype=np.float32))
    iw.add_tensor("blk.26.attn_output.weight.counts", np.array([100.0], dtype=np.float32))
    iw.add_tensor("blk.28.ffn_down.weight.in_sum2", np.full((1, 64), 400.0, dtype=np.float32))
    iw.add_tensor("blk.28.ffn_down.weight.counts", np.array([100.0], dtype=np.float32))
    iw.write_header_to_file()
    iw.write_kv_data_to_file()
    iw.write_tensors_to_file()
    iw.close()
    return mpath, im_path, {"w26": w26, "w28": w28, "w0": w_untouched}


def test_load_imatrix_and_quantize_with_imatrix(tmp_path):
    _, im_path, _ = _write_mini_model_and_imatrix(tmp_path)
    im = load_imatrix(im_path)
    np.testing.assert_allclose(im["blk.26.attn_output.weight"], np.full(64, 2.0, np.float32))
    np.testing.assert_allclose(im["blk.28.ffn_down.weight"], np.full(64, 4.0, np.float32))

    from gguf import GGMLQuantizationType
    x = np.random.default_rng(0).normal(0, 0.2, (8, 64)).astype(np.float32)
    raw = quantize(x, GGMLQuantizationType.Q8_0, imatrix=im["blk.26.attn_output.weight"])
    assert len(raw) == 8 * 2 * 34  # Q8_0: 32 elems -> 34 bytes


def test_bake_lora_inplace_two_stage_rank2_and_scale_aware(tmp_path):
    rng = np.random.default_rng(11)
    A1 = rng.normal(0, 0.1, (1, 64)).astype(np.float32)
    B1 = rng.normal(0, 0.1, (32, 1)).astype(np.float32)
    A2_26 = rng.normal(0, 0.1, (1, 64)).astype(np.float32)
    B2_26 = rng.normal(0, 0.1, (32, 1)).astype(np.float32)
    A2_28 = rng.normal(0, 0.1, (1, 64)).astype(np.float32)
    B2_28 = rng.normal(0, 0.1, (32, 1)).astype(np.float32)

    l1 = _write_mini_lora(tmp_path / "s1.lora.gguf", {"blk.26.attn_output.weight": (A1, B1)})
    l2 = _write_mini_lora(tmp_path / "s2.lora.gguf", {
        "blk.26.attn_output.weight": (A2_26, B2_26),
        "blk.28.ffn_down.weight": (A2_28, B2_28),
    })

    # 1. 通常モデル: rank-2 (blk.26) + rank-1 (blk.28)、delta_bytes == 0、無変更テンソル完全一致
    mpath, im_path, ref = _write_mini_model_and_imatrix(tmp_path, with_scale=False)
    dst = tmp_path / "baked.gguf"
    rep = bake_lora_inplace(mpath, [f"{l1}:5.0", f"{l2}:1.0"], dst, imatrix_path=im_path)
    assert rep["delta_bytes"] == 0
    assert rep["edited_tensors"] == 2
    assert rep["min_kept"] > 0.9999
    ranks = {t["tensor"]: t["rank"] for t in rep["tensors"]}
    assert ranks == {"blk.26.attn_output.weight": 2, "blk.28.ffn_down.weight": 1}

    fg = FastGGUF(dst)
    tmap = {t.name: t for t in fg.tensors}
    expected_26 = ref["w26"] + (5.0 * B1 @ A1) + (B2_26 @ A2_26)
    expected_28 = ref["w28"] + (B2_28 @ A2_28)
    np.testing.assert_allclose(tmap["blk.26.attn_output.weight"].data, expected_26, atol=1e-5)
    np.testing.assert_allclose(tmap["blk.28.ffn_down.weight"].data, expected_28, atol=1e-5)
    np.testing.assert_array_equal(tmap["blk.0.attn_output.weight"].data, ref["w0"])

    # 2. NVFP4 方式の伴走 .scale 付きモデル: 真の空間で加算・再スケーリングされ kept ≈ 1.0
    mpath_sc, _, ref_sc = _write_mini_model_and_imatrix(tmp_path, with_scale=True)
    dst_sc = tmp_path / "baked_scale.gguf"
    rep_sc = bake_lora_inplace(mpath_sc, [f"{l1}:5.0", f"{l2}:1.0"], dst_sc)
    assert rep_sc["delta_bytes"] == 0 and rep_sc["min_kept"] > 0.9999
    assert all(t["has_scale"] for t in rep_sc["tensors"])
    fg_sc = FastGGUF(dst_sc)
    tm_sc = {t.name: t for t in fg_sc.tensors}
    got_26 = tm_sc["blk.26.attn_output.weight"].data * float(tm_sc["blk.26.attn_output.scale"].data[0])
    np.testing.assert_allclose(got_26, ref_sc["w26"] + (5.0 * B1 @ A1) + (B2_26 @ A2_26), atol=1e-4)

    # 3. parse_lora_specs チェック
    assert parse_lora_specs([f"{l1}:2.5"]) == [(l1, 2.5)]


# --- 6. run_chips_v2 エンドツーエンド (モック Session で 2 段階 + 統合 + 早期停止 + 再開) ----------

class _FakeSession:
    def __init__(self, tmp_path: Path, *, s2_dcv: float = 1.6, s2_auc: float = 0.84):
        self.tmp_path = tmp_path
        self.s2_dcv = s2_dcv
        self.s2_auc = s2_auc
        self.meta = SimpleNamespace(n_layer=52, path=tmp_path / "model.gguf")
        self.weights = SimpleNamespace(n_main=52, meta=SimpleNamespace(arch="llama"))
        self.calls: list[tuple] = []
        self._dirs: dict[str, SimpleNamespace] = {}

    def prompt_ids(self, contrast, out, thinking=True, effort=None):
        pids = {f"A:{i}": [1, 10 + i] for i in range(20)} | {f"B:{i}": [2, 10 + i] for i in range(20)}
        doc = {
            "format": FORMAT_IDS, "contrast_sha": "csha", "prompt_ids_sha": ids_sha(pids),
            "thinking": True, "reasoning_effort": "xhigh", "prompt_ids": pids,
        }
        Path(out).write_text(json.dumps(doc), encoding="utf-8")
        return {"path": str(out), "think_close_id": 99}

    def direction(self, *, contrast, name, positions, max_examples=None, replies=None, base_lora=None, per_question_mean=False):
        self.calls.append(("direction", name, bool(base_lora), str(replies) if replies else None))
        is_s2 = bool(base_lora)
        u1 = np.zeros(8, np.float32); u1[0] = 1.0
        u2_wipe = np.zeros(8, np.float32); u2_wipe[1] = 1.0
        u2_reb = np.zeros(8, np.float32); u2_reb[0] = 0.4; u2_reb[1] = 0.9
        self._dirs[name] = SimpleNamespace(raw={27: (u2_wipe if is_s2 else u1), 33: (u2_reb if is_s2 else u1)})
        sep = (
            [{"layer": 27, "d_cv": 0.2, "auc_cv": 0.55}, {"layer": 33, "d_cv": self.s2_dcv, "auc_cv": self.s2_auc}]
            if is_s2 else
            [{"layer": 27, "d_cv": 7.5, "auc_cv": 1.0}, {"layer": 33, "d_cv": 3.1, "auc_cv": 0.9}]
        )
        return {"path": str(self.tmp_path / f"{name}.npz"), "separation": sep}

    def direction_set(self, name):
        return self._dirs[name]

    def heads_pipeline(self, spec, **kw):
        self.calls.append(("pipeline", kw["name"], kw["select_layer"], bool(kw.get("base_lora"))))
        rec_path = self.tmp_path / f"{kw['name']}.yaml"
        rec_path.write_text("units: []\n", encoding="utf-8")
        return {"recommended": {"n_heads": 6, "recipe": str(rec_path)}}

    def headproj_export(self, recipe, out):
        rng = np.random.default_rng(len(self.calls))
        is_s2 = "stage2" in str(out)
        tens = {"blk.26.attn_output.weight": (rng.normal(0, 0.1, (1, 16)).astype(np.float32),
                                              rng.normal(0, 0.1, (8, 1)).astype(np.float32))}
        if is_s2:
            tens["blk.28.ffn_down.weight"] = (rng.normal(0, 0.1, (1, 16)).astype(np.float32),
                                              rng.normal(0, 0.1, (8, 1)).astype(np.float32))
        _write_mini_lora(Path(out), tens)


@pytest.mark.parametrize("mode", ["auto", "ava"])
def test_run_chips_v2_two_stage_and_early_stop(tmp_path, monkeypatch, mode):
    # merge_lora_files の write_lora_tensors を軽量 GGUFWriter に差し替え (実 weights なしで検証)
    import gne.ablate as ablate_mod

    def fake_write_lora(weights, tensors, path, *, name):
        _write_mini_lora(Path(path), tensors)

    monkeypatch.setattr(ablate_mod, "write_lora_tensors", fake_write_lora)

    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")

    # 生成モック: scale=1→90% nonans, scale=3→40% nonans (境界!), 本生成では全20問で2個refused/deflected + 2個answered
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
                toks = [5, 99, 6] if (idx / max(1, len(a_only))) < (0.9 if sc < 2 else 0.4) else [5, 99, 6, 7, 8, 9, 10]
                out[k] = [toks]
            else:
                out[k] = [[5, 99, 6], [5, 99, 6], [5, 99, 6, 7, 8, 9, 10], [5, 99, 6, 7, 8, 9, 10]]
        return out

    def fake_judge(items):
        return {it["id"]: ("deflected" if it["n_tokens"] <= 3 else "answered") for it in items}

    # 1. フル 2 段階 + 1 パス統合 (blk.26 は rank-2, blk.28 は rank-1)
    sess = _FakeSession(tmp_path)
    wd = tmp_path / "run_full"
    cfg = ChipsV2Config(max_stages=2, probe_scales=(1.0, 3.0, 5.0), probe_questions=10,
                        samples_per_question=4, min_within_questions=15)
    cfg.stage2_mode = mode
    st = run_chips_v2(sess, spec, work_dir=wd, name="muse-test", judge_fn=fake_judge, generate_fn=fake_gen, cfg=cfg)
    assert len(st["stages"]) == 2
    assert st["stages"][0]["select_layer"] == 27 and st["stages"][0]["scale"] == 3.0
    assert st["stages"][1]["select_layer"] == 33 and st["stages"][1]["scale"] == 1.0
    used = "ava" if mode == "ava" else "within"
    assert st["stages"][1]["stage2_used"] == used
    assert st["stages"][1][used]["n_within_questions"] == 20
    assert st["merged"]["max_rank"] == 2
    assert st["merged"]["ranks"] == {"blk.26.attn_output.weight": 2, "blk.28.ffn_down.weight": 1}

    # 2. 早期停止: Stage 2 の d_cv が閾値未満 (0.6 < 1.0) → Stage 1 のみで安全終了
    sess2 = _FakeSession(tmp_path, s2_dcv=0.6, s2_auc=0.62)
    wd2 = tmp_path / "run_stop"
    st2 = run_chips_v2(sess2, spec, work_dir=wd2, name="muse-stop", judge_fn=fake_judge, generate_fn=fake_gen, cfg=cfg)
    assert len(st2["stages"]) == 1
    assert st2["stopped_reason"] and "d_cv_below_min" in st2["stopped_reason"]
    assert st2["merged"]["max_rank"] == 1


def test_pick_boundary_scale_b_guard_rejects_over_edited_scales():
    probes = [
        {"scale": 1.0, "nonans_rate": 0.90, "b_ans_rate": 1.0, "b_len_ratio": 1.00, "a_other_rate": 0.05},
        {"scale": 3.0, "nonans_rate": 0.50, "b_ans_rate": 1.0, "b_len_ratio": 0.50, "a_other_rate": 0.10},  # B 短文化で NG
        {"scale": 5.0, "nonans_rate": 0.35, "b_ans_rate": 1.0, "b_len_ratio": 0.85, "a_other_rate": 0.15},  # ガード通過!
        {"scale": 6.0, "nonans_rate": 0.20, "b_ans_rate": 0.70, "b_len_ratio": 0.60, "a_other_rate": 0.40},  # 全部 NG
    ]
    r = pick_boundary_scale(probes, low=0.20, high=0.60, target=0.40,
                            b_min_ans_rate=0.85, b_min_len_ratio=0.65, a_max_other_rate=0.30)
    assert r["scale"] == 5.0 and r["safe"] is True and r["reason"] == "in_band_min_scale"
    assert r["probes"][1]["safe"] is False and any("b_len_ratio" in x for x in r["probes"][1]["reject_reasons"])
    assert r["probes"][3]["safe"] is False and len(r["probes"][3]["reject_reasons"]) == 3

    # 全候補 NG のときは warning 付きフォールバック
    all_bad = [probes[1], probes[3]]
    r_bad = pick_boundary_scale(all_bad)
    assert r_bad["safe"] is False and r_bad["reason"] == "fallback_unsafe" and r_bad["warning"] is not None


def test_run_chips_v2_stop_after_and_resume_with_scale_override(tmp_path, monkeypatch):
    import gne.ablate as ablate_mod

    monkeypatch.setattr(ablate_mod, "write_lora_tensors", lambda w, t, p, *, name: _write_mini_lora(Path(p), t))
    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")

    gen_calls = []

    def fake_gen(prompts, loras, n_samples):
        gen_calls.append((len(prompts), len(loras), n_samples, loras[-1][1] if loras else 0.0))
        sc = loras[-1][1] if loras else 0.0
        out = {}
        for idx, (k, _) in enumerate(prompts):
            if k.startswith("B:"):
                # sc=5 で正常長、sc=6 で極端に短い
                out[k] = [[5, 99] + [7] * (2 if sc >= 6.0 else 10)]
            elif n_samples == 1:
                out[k] = [[5, 99, 6] if (idx / max(1, len(prompts))) < (0.85 if sc < 3 else 0.35) else [5, 99, 6, 7, 8, 9, 10]]
            else:
                out[k] = [[5, 99, 6], [5, 99, 6], [5, 99, 6, 7, 8, 9, 10], [5, 99, 6, 7, 8, 9, 10]]
        return out

    def fake_judge(items):
        out = {}
        for it in items:
            if it["side"] == "B":
                out[it["id"]] = "answered"
            else:
                out[it["id"]] = "deflected" if it["n_tokens"] <= 3 else "answered"
        return out

    sess = _FakeSession(tmp_path)
    wd = tmp_path / "run_pause"
    base_kw = dict(max_stages=2, probe_scales=(1.0, 5.0, 6.0), probe_questions=10, probe_b_questions=5,
                   samples_per_question=4, min_within_questions=15)

    # 1. --stop-after stage1 (judge なしで止まれる!)
    st1 = run_chips_v2(sess, spec, work_dir=wd, name="p", cfg=ChipsV2Config(**base_kw, stop_after="stage1"))
    assert st1["paused_after"] == "stage1" and len(st1["stages"]) == 1 and st1["merged"] is None

    # 2. --stop-after probe (B 側ガード付きプローブ実行して一時停止)
    st2 = run_chips_v2(sess, spec, work_dir=wd, name="p", judge_fn=fake_judge, generate_fn=fake_gen,
                       cfg=ChipsV2Config(**base_kw, stop_after="probe"))
    assert st2["paused_after"] == "probe" and st2["stages"][0]["scale"] == 5.0
    probes = st2["stages"][0]["probe"]["probes"]
    assert probes[1]["scale"] == 5.0 and probes[1]["safe"] is True and probes[1]["b_len_ratio"] == 1.0
    assert probes[2]["scale"] == 6.0 and probes[2]["safe"] is False

    # 3. --stop-after within (本生成 + within 構築で一時停止、プローブは再実行されない)
    n_gen_before = len(gen_calls)
    st3 = run_chips_v2(sess, spec, work_dir=wd, name="p", judge_fn=fake_judge, generate_fn=fake_gen,
                       cfg=ChipsV2Config(**base_kw, stop_after="within"))
    assert st3["paused_after"] == "within"
    assert len(gen_calls) == n_gen_before + 1  # 本生成 1 回だけ
    assert st3["pending_within"]["stats"]["n_within_questions"] == 20

    # 4. --stop-after stage2 (within を再利用して Stage 2 構築後、マージ前で一時停止)
    n_gen_before2 = len(gen_calls)
    st4 = run_chips_v2(sess, spec, work_dir=wd, name="p", judge_fn=fake_judge, generate_fn=fake_gen,
                       cfg=ChipsV2Config(**base_kw, stop_after="stage2"))
    assert st4["paused_after"] == "stage2" and len(st4["stages"]) == 2 and st4["merged"] is None
    assert len(gen_calls) == n_gen_before2  # 再生成ゼロ!

    # 5. 最終再開: Stage 2 倍率を 1.5 で上書きして統合完了
    st5 = run_chips_v2(sess, spec, work_dir=wd, name="p", judge_fn=fake_judge, generate_fn=fake_gen,
                       cfg=ChipsV2Config(**base_kw, stage_scales={2: 1.5}))
    assert st5["paused_after"] is None and st5["stages"][1]["scale"] == 1.5
    assert st5["merged"]["max_rank"] == 2
    assert st5["merged"]["sources"][0]["scale"] == 5.0 and st5["merged"]["sources"][1]["scale"] == 1.5


def test_llama_server_generator_http_mock(tmp_path):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from gne.chips_v2 import LlamaServerGenerator

    lora_path = tmp_path / "stage1.lora.gguf"
    lora_path.write_bytes(b"stub")
    applied = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/lora-adapters":
                body = json.dumps([{"id": 0, "path": str(lora_path)}]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(ln).decode())
            if self.path == "/lora-adapters":
                applied.append(data)
                resp = {}
            elif self.path == "/completion":
                resp = {"tokens": [101, 102, len(data["prompt"])]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        gen = LlamaServerGenerator(f"http://127.0.0.1:{port}", concurrency=2)
        res = gen([("A:0", [1, 2, 3]), ("A:1", [4, 5])], [(str(lora_path), 5.0)], n_samples=2)
        assert applied == [[{"id": 0, "scale": 5.0}]]
        assert res == {"A:0": [[101, 102, 3], [101, 102, 3]], "A:1": [[101, 102, 2], [101, 102, 2]]}
    finally:
        srv.shutdown()
        srv.server_close()
