"""弾性 K-loop (dory2) 構造対応と single-shot BF16+dW 焼き込み + IQ1_S 保護の単体・結合テスト。"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gguf import GGMLQuantizationType, GGUFWriter
from gguf import quants as gquants

from gne.arch import arch_info
from gne.gguf_fast import FastGGUF
from gne.inplace_bake import (
    UNSAFE_INPLACE_QTYPES,
    bake_and_quantize_singleshot,
    bake_lora_inplace,
)
from gne.loop import ElasticLoopPlan, elastic_plan_of
from gne.steer import GneError
from gne.weights import Weights
from tests.test_chips_v2 import _write_mini_lora

DORY2_PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"


# --- 1. 弾性 K-loop (ElasticLoopPlan / dory2) ------------------------------------------------------

def test_elastic_loop_plan_dory2_4b_schedule():
    meta = {
        "dory2.block_count": 52,
        "dory2.input_layer_count": 14,
        "dory2.recurrent_layer_count": 24,
        "dory2.output_layer_count": 14,
        "dory2.num_loops": 4,
        "dory2.loop_conditioning.max_loops": 4,
        "dory2.layer_pattern": DORY2_PATTERN,
        "dory2.recurrent_kv_cache_mode": "per_loop",
        "dory2.loop_input_mixing": True,
        "dory2.loop_adapter_rank": 256,
    }
    plan = elastic_plan_of(lambda k, d=None: meta.get(k, d), "dory2")
    assert isinstance(plan, ElasticLoopPlan)
    assert (plan.n_stored, plan.rec_start, plan.rec_end) == (52, 14, 38)
    assert [plan.n_exec(k) for k in (1, 2, 3, 4)] == [52, 76, 100, 124]

    # セグメント・種別
    assert plan.segment(0) == "input" and plan.segment(13) == "input"
    assert plan.segment(14) == "recurrent" and plan.segment(37) == "recurrent"
    assert plan.segment(38) == "output" and plan.segment(51) == "output"
    assert plan.is_recurrent(14) and not plan.is_recurrent(13) and not plan.is_recurrent(38)
    assert plan.layer_kind(0) == "deltaproduct"
    assert plan.layer_kind(1) == "ffn"
    assert plan.layer_kind(5) == "attention"

    # K=2 実行段 <-> 保存層の双方向対応
    assert plan.steps_of(0, k=2) == [0]
    assert plan.steps_of(14, k=2) == [14, 38]
    assert plan.steps_of(37, k=2) == [37, 61]
    assert plan.steps_of(38, k=2) == [62]
    assert plan.steps_of(51, k=2) == [75]
    assert plan.stored_of_step(38, k=2) == 14 and plan.loop_of_step(38, k=2) == 2
    assert plan.stored_of_step(62, k=2) == 38 and plan.loop_of_step(62, k=2) == 0
    assert "loop 2/2" in plan.label(38, k=2)
    assert "blk.38 (output)" in plan.label(62, k=2)

    sched = plan.schedule(k=2)
    assert len(sched) == 76
    assert sched[14] == {"step": 14, "stored": 14, "segment": "recurrent", "loop": 1, "kind": "deltaproduct"}
    assert sched[38] == {"step": 38, "stored": 14, "segment": "recurrent", "loop": 2, "kind": "deltaproduct"}
    assert "dory2" in plan.summary()

    # 範囲外 K や block_count 不一致は GneError
    with pytest.raises(GneError):
        plan.n_exec(5)
    bad_meta = {**meta, "dory2.block_count": 50}
    with pytest.raises(GneError):
        elastic_plan_of(lambda k, d=None: bad_meta.get(k, d), "dory2")


def test_weights_and_arch_info_detect_dory2_mini_gguf(tmp_path):
    """4 層ミニ dory2 GGUF (1 input M + 2 recurrent M/- + 1 output *) を Weights / arch_info で検出。"""
    d, n_ff = 16, 32
    mpath = tmp_path / "mini_dory2.gguf"
    w = GGUFWriter(str(mpath), arch="dory2")
    w.add_string("general.name", "Mini-Dory2")
    w.add_uint32("dory2.block_count", 4)
    w.add_uint32("dory2.embedding_length", d)
    w.add_uint32("dory2.feed_forward_length", n_ff)
    w.add_uint32("dory2.attention.head_count", 4)
    w.add_uint32("dory2.attention.head_count_kv", 2)
    w.add_uint32("dory2.ssm.time_step_rank", 4)
    w.add_uint32("dory2.ssm.group_count", 2)
    w.add_uint32("dory2.input_layer_count", 1)
    w.add_uint32("dory2.recurrent_layer_count", 2)
    w.add_uint32("dory2.output_layer_count", 1)
    w.add_uint32("dory2.num_loops", 3)
    w.add_uint32("dory2.loop_conditioning.max_loops", 4)
    w.add_string("dory2.layer_pattern", "MM-*")

    z = np.zeros((d, d), dtype=np.float32)
    # blk.0: input Gated DeltaProduct (M)
    w.add_tensor("blk.0.ssm_alpha.weight", z)
    w.add_tensor("blk.0.ssm_beta.weight", z)
    w.add_tensor("blk.0.ssm_out.weight", z)
    w.add_tensor("blk.0.attn_q.weight", z)
    # blk.1: recurrent Gated DeltaProduct (M)
    w.add_tensor("blk.1.ssm_alpha.weight", z)
    w.add_tensor("blk.1.ssm_beta.weight", z)
    w.add_tensor("blk.1.ssm_out.weight", z)
    # blk.2: recurrent ReLU^2 FFN (-)
    w.add_tensor("blk.2.ffn_up.weight", np.zeros((n_ff, d), dtype=np.float32))
    w.add_tensor("blk.2.ffn_down.weight", np.zeros((d, n_ff), dtype=np.float32))
    # blk.3: output Attention (*)
    w.add_tensor("blk.3.attn_q.weight", z)
    w.add_tensor("blk.3.attn_output.weight", z)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    wts = Weights(mpath)
    assert wts.loop is None
    assert wts.elastic_loop is not None
    assert wts.elastic_loop.n_exec(3) == 8  # 1 + 3*2 + 1
    ai = arch_info(wts)
    assert ai.elastic_loop is not None and ai.elastic_loop["n_exec"] == 8
    assert [li.segment for li in ai.layers] == ["input", "recurrent", "recurrent", "output"]
    assert [li.mixer for li in ai.layers] == ["linear_attention", "linear_attention", "none", "attention"]
    assert [li.ffn for li in ai.layers] == ["none", "none", "dense", "none"]
    assert [li.head_writer for li in ai.layers] == ["ssm_out", "ssm_out", None, "attn_output"]
    notes = wts.check_arch()
    assert any("弾性 K-loop" in n and "blk.1〜2" in n for n in notes)


# --- 2. IQ1_S 保護 & single-shot BF16+dW 焼き込み -------------------------------------------------

def test_bake_lora_inplace_blocks_iq1_s_before_copy(tmp_path, monkeypatch):
    """対象テンソルが IQ1_S なら出力ファイル作成前に BAKE_UNSAFE_QTYPE で中断する。"""
    import gne.inplace_bake as ib

    assert "IQ1_S" in UNSAFE_INPLACE_QTYPES
    src = tmp_path / "dummy_iq1s.gguf"
    src.write_bytes(b"stub")
    dst = tmp_path / "should_not_exist.gguf"

    A = np.ones((1, 32), dtype=np.float32) * 0.01
    B = np.ones((16, 1), dtype=np.float32) * 0.01
    lora = _write_mini_lora(tmp_path / "s1.lora.gguf", {"blk.14.ffn_down.weight": (A, B)})

    fake_t = SimpleNamespace(name="blk.14.ffn_down.weight", tensor_type=SimpleNamespace(name="IQ1_S"))
    monkeypatch.setattr(ib, "FastGGUF", lambda p: SimpleNamespace(tensors=[fake_t], parts=[src]))

    with pytest.raises(GneError) as ei:
        bake_lora_inplace(src, [f"{lora}:1.0"], dst)
    assert ei.value.code == "BAKE_UNSAFE_QTYPE"
    assert "IQ1_S" in str(ei.value)
    assert not dst.exists()


def _write_mini_bf16_gguf(path: Path, tensors: dict[str, np.ndarray]) -> Path:
    w = GGUFWriter(str(path), arch="llama")
    for name, arr in tensors.items():
        qbytes = gquants.quantize(arr.astype(np.float32), GGMLQuantizationType.BF16)
        w.add_tensor(name, qbytes, raw_dtype=GGMLQuantizationType.BF16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_bake_and_quantize_singleshot_bf16_pipeline(tmp_path):
    """実 BF16 GGUF へ exact same-size 焼き込み → モック llama-quantize で複数量子化版を一発生成。"""
    rng = np.random.default_rng(2026)
    w14 = rng.normal(0, 0.25, (32, 64)).astype(np.float32)
    w0 = rng.normal(0, 0.25, (32, 64)).astype(np.float32)
    src_bf16 = _write_mini_bf16_gguf(
        tmp_path / "DoryTest-BF16.gguf",
        {"blk.14.ffn_down.weight": w14, "blk.0.ffn_down.weight": w0},
    )

    # BF16 量子化・逆量子化後の基準値に対して明確な編集量 dW を乗せる
    A = rng.normal(0, 0.15, (2, 64)).astype(np.float32)
    B = rng.normal(0, 0.15, (32, 2)).astype(np.float32)
    lora = _write_mini_lora(tmp_path / "chips.lora.gguf", {"blk.14.ffn_down.weight": (A, B)})

    # モック llama-quantize スクリプト (引数を記録しつつ出力 GGUF を書く)
    log_path = tmp_path / "qcalls.jsonl"
    qbin = tmp_path / "mock_quantize.py"
    qbin.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        "args = sys.argv[1:]\n"
        "with log.open('a', encoding='utf-8') as f: f.write(json.dumps(args) + '\\n')\n"
        "# args: [--imatrix IM] SRC DST QTYPE [THREADS]\n"
        "pos = []\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    if args[i] == '--imatrix': i += 2; continue\n"
        "    pos.append(args[i]); i += 1\n"
        "src_p, dst_p, qname = pos[0], pos[1], pos[2]\n"
        "pathlib.Path(dst_p).write_bytes(f'QUANT:{qname}:'.encode() + pathlib.Path(src_p).read_bytes()[:64])\n",
        encoding="utf-8",
    )
    qbin.chmod(qbin.stat().st_mode | stat.S_IEXEC)

    out_dir = tmp_path / "release"
    rep = bake_and_quantize_singleshot(
        src_bf16,
        [f"{lora}:1.0"],
        out_dir,
        ["Q8_0", "Q4_K_M"],
        quantize_bin=qbin,
        threads=4,
        min_kept_abort=0.95,
    )

    # 1. BF16 焼き込み精度と delta=+0 確認
    b = rep["bf16"]
    assert b["delta_bytes"] == 0
    assert b["qtypes"] == ["BF16"]
    assert b["min_kept"] > 0.995
    bf16_path = Path(b["dst"])
    assert bf16_path.name == "DoryTest-BF16.gguf" and bf16_path.is_file()

    # 2. BF16 の無変更テンソルはバイト完全一致、変更テンソルは W + B@A に一致
    fg_src = FastGGUF(src_bf16)
    fg_dst = FastGGUF(bf16_path)
    ts_src = {t.name: t for t in fg_src.tensors}
    ts_dst = {t.name: t for t in fg_dst.tensors}
    np.testing.assert_array_equal(ts_dst["blk.0.ffn_down.weight"].data, ts_src["blk.0.ffn_down.weight"].data)
    w14_src = gquants.dequantize(ts_src["blk.14.ffn_down.weight"].data, GGMLQuantizationType.BF16)
    w14_dst = gquants.dequantize(ts_dst["blk.14.ffn_down.weight"].data, GGMLQuantizationType.BF16)
    np.testing.assert_allclose(w14_dst, w14_src + B @ A, atol=2e-2)

    # 3. 量子化出力と引数確認
    assert [q["quant"] for q in rep["quants"]] == ["Q8_0", "Q4_K_M"]
    for qr in rep["quants"]:
        assert Path(qr["path"]).is_file() and qr["bytes"] > 0 and len(qr["sha256"]) == 64
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    assert calls[0][-2:] == ["Q8_0", "4"] and calls[1][-2:] == ["Q4_K_M", "4"]

    # 4. keep_bf16=False なら一時 BF16 を後片付け
    out_dir2 = tmp_path / "release_drop"
    rep2 = bake_and_quantize_singleshot(
        src_bf16, [f"{lora}:1.0"], out_dir2, ["Q6_K"], quantize_bin=qbin, keep_bf16=False,
    )
    assert rep2["bf16"].get("removed_after_quant") is True
    assert not Path(rep2["bf16"]["dst"]).exists()
    assert Path(rep2["quants"][0]["path"]).is_file()

    # 5. 量子化済み (Q8_0) ファイルを single-shot 元に渡すと拒否される
    q8_path = tmp_path / "already_q8.gguf"
    qw = GGUFWriter(str(q8_path), arch="llama")
    q8_bytes = gquants.quantize(w14, GGMLQuantizationType.Q8_0)
    qw.add_tensor("blk.14.ffn_down.weight", q8_bytes, raw_dtype=GGMLQuantizationType.Q8_0)
    qw.write_header_to_file()
    qw.write_kv_data_to_file()
    qw.write_tensors_to_file()
    qw.close()
    with pytest.raises(GneError) as ei2:
        bake_and_quantize_singleshot(q8_path, [f"{lora}:1.0"], tmp_path / "bad_out", ["Q4_K_M"], quantize_bin=qbin)
    assert ei2.value.code == "BAD_ARGS"


def test_export_surgical_ffn_lora_from_writes_npz(tmp_path, monkeypatch):
    """writes.npz → export_surgical_ffn_lora で B 保護トップ k% を単一 rank-1 LoRA として書き出せることを確認。"""
    import gne.ablate as ablate_mod
    from gne.headproj import export_surgical_ffn_lora, load_lora_tensors

    rng = np.random.default_rng(55)
    d, n_ff = 24, 100
    W2 = rng.normal(0, 0.2, (d, n_ff)).astype(np.float32)
    W3 = rng.normal(0, 0.2, (d, n_ff)).astype(np.float32)

    diff2 = rng.uniform(0.0, 1.0, n_ff).astype(np.float32)
    be2 = rng.uniform(0.1, 1.0, n_ff).astype(np.float32)
    diff2[[0, 1]] = [10.0, 9.0]
    be2[[0, 1]] = [100.0, 90.0]  # 無害ハブ → b_cap_pct=97 で保護される
    diff2[10:15] = [8.0, 7.5, 7.0, 6.5, 6.0]
    be2[10:15] = 0.2

    diff3 = rng.uniform(0.0, 1.0, n_ff).astype(np.float32)
    be3 = rng.uniform(0.1, 1.0, n_ff).astype(np.float32)
    diff3[20:25] = [8.0, 7.5, 7.0, 6.5, 6.0]
    be3[20:25] = 0.2

    npz_path = tmp_path / "m.writes.npz"
    np.savez_compressed(
        npz_path,
        neuron_a_sel_2=diff2, neuron_b_sel_2=np.zeros(n_ff, np.float32), neuron_b_energy_2=be2,
        neuron_a_sel_3=diff3, neuron_b_sel_3=np.zeros(n_ff, np.float32), neuron_b_energy_3=be3,
    )

    class _MockWeights:
        def __init__(self):
            self.meta = SimpleNamespace(name="MockModel", n_layer=4, n_ff_at=lambda L: n_ff)
            self.arch = SimpleNamespace(layers=[SimpleNamespace(ffn="dense", post_norm_ffn="", post_norm_mixer="") for _ in range(4)])

        def stored(self, L): return L
        def has_tensor(self, name): return True
        def down_matrix(self, L): return W2 if L == 2 else W3

    d1 = np.zeros(d, dtype=np.float32); d1[0] = 1.0
    dirs = {"d1": SimpleNamespace(name="d1", raw={2: d1, 3: d1})}

    def fake_write(weights, tensors, path, *, name, kv=None):
        p = _write_mini_lora(Path(path), tensors)
        return {"path": str(p), "bytes": p.stat().st_size, "general_name": name}

    monkeypatch.setattr(ablate_mod, "write_lora_tensors", fake_write)

    out_lora = tmp_path / "surgical.lora.gguf"
    rep = export_surgical_ffn_lora(
        _MockWeights(), npz_path, "d1", out_lora, dirs,
        top_k=5, b_cap_pct=97.0, correction=False,
    )
    assert rep["n_tensors"] == 2
    assert rep["max_rank"] == 1
    assert rep["total_neurons"] == 10
    assert rep["total_blocked_by_b_cap"] == 2  # L2 のハブ 2 個を保護
    assert rep["ranks"] == {"blk.2.ffn_down.weight": 1, "blk.3.ffn_down.weight": 1}

    loaded = load_lora_tensors(out_lora)
    A2, B2 = loaded["blk.2.ffn_down.weight"]
    assert A2.shape == (1, n_ff) and B2.shape == (d, 1)
    # 保護されたハブ 0, 1 は 0 のまま、選ばれた 10..14 のみ非ゼロ
    assert A2[0, 0] == 0.0 and A2[0, 1] == 0.0
    assert np.all(A2[0, 10:15] != 0.0)
    np.testing.assert_allclose(d1 @ (W2 + B2 @ A2)[:, 10:15], 0.0, atol=1e-5)

