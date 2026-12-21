"""NemoChonk-Nano-95B-A7B (nemochonk arch) pre-flight patches:
1. 3-stream hyper-connection `l_out-L` capture layout `(T * n_embd, hc)` vs qwen4exp `(T * hc, n_embd)` & `NO_CVEC`.
2. `arch_info`, `Weights.latent_up`, `ProjBuilder` (`attn`, `ffn`, `shexp`, `latent`, MQA `head`), and `screen_writers_proj`.
3. Multi-shard split GGUF exact same-size (`delta = +0`) in-place baking & rollback on abort.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gguf import GGMLQuantizationType, GGUFWriter

from gne.capture import Capture
from gne.engine import NO_CVEC
from gne.gguf_fast import FastGGUF
from gne.headproj import ProjBuilder, ProjHead, layer_summary, parse_proj_specs
from gne.inplace_bake import bake_lora_inplace
from gne.steer import GneError, Recipe, parse_unit
from gne.unitwrites import LAYER_KINDS, screen_writers_proj, writer_candidates
from gne.weights import Weights


# --- 1. 3-stream hyper-connections capture reshape & NO_CVEC --------------------------------------

def test_nemochonk_in_no_cvec():
    assert "nemochonk" in NO_CVEC and "qwen4exp" in NO_CVEC


def test_capture_hc_streams_nemochonk_and_qwen4exp_layouts(monkeypatch):
    """nemochonk: ggml [3, n_embd * T] -> numpy (T * n_embd, 3) -> mean(axis=2) -> (T, n_embd).
    qwen4exp:  ggml [n_embd, 3, T]   -> numpy (T * 3, n_embd)   -> mean(axis=1) -> (T, n_embd)."""
    import gne.capture as cap_mod

    T, D, HC = 4, 16, 3
    rng = np.random.default_rng(7)
    # True per-stream activations (T, D, HC)
    streams_tdh = rng.standard_normal((T, D, HC)).astype(np.float32)
    expected = streams_tdh.mean(axis=2)

    # nemochonk layout: (T * D, HC)
    nemo_buf = streams_tdh.reshape(T * D, HC).copy()
    # qwen4exp layout: (T * HC, D)
    qwen_buf = np.transpose(streams_tdh, (0, 2, 1)).reshape(T * HC, D).copy()

    def _run_one(buf_2d: np.ndarray, *, hc_embd: int, want_raw: bool):
        nrows, ne0 = buf_2d.shape
        raw_bytes = buf_2d.tobytes()

        class FakeLib:
            def ggml_get_name(self, _t):
                return b"l_out-5"

            def ggml_nbytes(self, _t):
                return len(raw_bytes)

            def ggml_nelements(self, _t):
                return buf_2d.size

            def ggml_nrows(self, _t):
                return nrows

            def ggml_element_size(self, _t):
                return 4

            def ggml_is_contiguous(self, _t):
                return True

            def ggml_backend_tensor_get(self, _t, dst_ptr, _off, nbytes):
                import ctypes
                ctypes.memmove(dst_ptr, raw_bytes, nbytes)

        monkeypatch.setattr(cap_mod, "libggml", FakeLib())
        wanted = {"l_out-5"} | ({"hc_streams-5"} if want_raw else set())
        c = Capture(wanted=lambda nm: nm in wanted)
        c.hc_streams = HC
        c.hc_embd = hc_embd
        assert c._on_tensor(1, True, None) is True
        assert c._on_tensor(1, False, None) is True
        return c.take()

    got_nemo = _run_one(nemo_buf, hc_embd=D, want_raw=True)
    assert got_nemo["l_out-5"].shape == (T, D)
    np.testing.assert_allclose(got_nemo["l_out-5"], expected, atol=1e-6)
    assert got_nemo["hc_streams-5"].shape == (T * D, HC)

    got_qwen = _run_one(qwen_buf, hc_embd=D, want_raw=False)
    assert got_qwen["l_out-5"].shape == (T, D)
    np.testing.assert_allclose(got_qwen["l_out-5"], expected, atol=1e-6)


# --- 2. Synthetic NemoChonk GGUF: arch_info, ProjBuilder, and stock-llama.cpp screening ----------

def _write_synthetic_nemochonk_gguf(path: Path, *, d: int = 32) -> Path:
    """4-layer mini NemoChonk:
    - L0: GDP (n_kv=0, 4 groups x 4 = 16) + dense ffn_down (64)
    - L1: MQA (n_head=4, n_kv=1, hd=8 -> 32) + Latent MoE (ffn_down_shexp 24, ffn_latent_up 12, ffn_down_exps)
    - L2: GDP (n_kv=0) + FFN-less (none)
    - L3: GDP (n_kv=0) + dense ffn_down (64)
    """
    rng = np.random.default_rng(123)
    w = GGUFWriter(str(path), arch="nemochonk")
    w.add_name("NemoChonk-Mini")
    w.add_uint32("nemochonk.block_count", 4)
    w.add_uint32("nemochonk.embedding_length", d)
    w.add_array("nemochonk.feed_forward_length", [64, 0, 0, 64])
    w.add_uint32("nemochonk.attention.head_count", 4)
    w.add_array("nemochonk.attention.head_count_kv", [0, 1, 0, 0])
    w.add_uint32("nemochonk.ssm.group_count", 4)
    w.add_uint32("nemochonk.hyper_connection.count", 3)
    w.add_uint32("nemochonk.expert_count", 4)
    w.add_uint32("nemochonk.expert_used_count", 2)

    def add_f32(name: str, shape: tuple[int, ...]):
        arr = (rng.standard_normal(shape) * 0.2).astype(np.float32)
        w.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)

    add_f32("token_embd.weight", (64, d))
    add_f32("output_norm.weight", (d,))
    add_f32("output.weight", (64, d))

    # L0: GDP + dense FFN
    add_f32("blk.0.ssm_a", (4,))
    add_f32("blk.0.attn_output.weight", (d, 16))
    add_f32("blk.0.ffn_down.weight", (d, 64))

    # L1: MQA + Latent Shortcut MoE
    add_f32("blk.1.attn_q.weight", (32, d))
    add_f32("blk.1.attn_k.weight", (8, d))
    add_f32("blk.1.attn_output.weight", (d, 32))
    add_f32("blk.1.ffn_down_shexp.weight", (d, 24))
    add_f32("blk.1.ffn_latent_up.weight", (d, 12))
    add_f32("blk.1.ffn_down_exps.weight", (4, 12, 8))

    # L2: GDP + FFN-less
    add_f32("blk.2.ssm_a", (4,))
    add_f32("blk.2.attn_output.weight", (d, 16))

    # L3: GDP + dense FFN
    add_f32("blk.3.ssm_a", (4,))
    add_f32("blk.3.attn_output.weight", (d, 16))
    add_f32("blk.3.ffn_down.weight", (d, 64))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_nemochonk_arch_projbuilder_and_recipe_roundtrip(tmp_path):
    gguf_path = _write_synthetic_nemochonk_gguf(tmp_path / "mini.gguf", d=32)
    w = Weights(gguf_path)
    ai = w.arch
    assert ai.arch == "nemochonk" and ai.hc_streams == 3
    # L0: GDP linear_attention, 4 groups x head_dim 4, attn_output writer, dense FFN
    assert ai.layers[0].mixer == "linear_attention" and ai.layers[0].head_writer == "attn_output"
    assert ai.layers[0].n_head == 4 and ai.layers[0].head_dim == 4 and ai.layers[0].ffn == "dense"
    # L1: MQA full attention, 4Q/1KV, head_dim 8, MoE+shared
    assert ai.layers[1].mixer == "attention" and ai.layers[1].head_writer == "attn_output"
    assert ai.layers[1].n_head == 4 and ai.layers[1].n_head_kv == 1 and ai.layers[1].head_dim == 8
    assert ai.layers[1].ffn == "moe+shared"
    # L2: FFN-less GDP
    assert ai.layers[2].mixer == "linear_attention" and ai.layers[2].ffn == "none"
    # Pre-norm only
    assert all(li.post_norm_mixer == "" and li.post_norm_ffn == "" for li in ai.layers)

    # Parse & YAML roundtrip for attn / ffn / shexp / latent / head
    specs = ["0:attn:s1@ref", "0:ffn:s1@ref", "1:shexp:s1@ref", "1:latent:s1@ref", "1:H2:s1@ref"]
    units = [parse_unit(sp) for sp in specs]
    rec = Recipe(units, w.meta.model_id, name="nemo-test", default_direction="ref")
    rec.validate()
    ypath = tmp_path / "nemo.yaml"
    rec.save(ypath)
    rec2 = Recipe.load(ypath)
    assert [u.kind for u in rec2.units] == ["attn", "ffn", "shexp", "latent", "head"]

    # ProjBuilder creates exact rank-1 LoRA removing 100% of r_hat from each writer
    rng = np.random.default_rng(9)
    dirs = {L: rng.standard_normal(32).astype(np.float32) for L in range(4)}
    ds = SimpleNamespace(name="ref", raw=dirs, meta={})
    b = ProjBuilder(w, {"ref": ds}, direction_layer="own")
    pheads = parse_proj_specs(specs)
    tens = b.tensors(pheads)
    assert set(tens) == {
        "blk.0.attn_output.weight",
        "blk.0.ffn_down.weight",
        "blk.1.attn_output.weight",
        "blk.1.ffn_down_shexp.weight",
        "blk.1.ffn_latent_up.weight",
    }
    for L, kind, tname in (
        (0, "attn", "blk.0.attn_output.weight"),
        (0, "ffn", "blk.0.ffn_down.weight"),
        (1, "shexp", "blk.1.ffn_down_shexp.weight"),
        (1, "latent", "blk.1.ffn_latent_up.weight"),
    ):
        A, B = tens[tname]
        W = b.W(L, kind)
        W_new = W + B @ A
        r_hat = dirs[L] / np.linalg.norm(dirs[L])
        np.testing.assert_allclose(r_hat @ W_new, np.zeros(W.shape[1]), atol=1e-5)

    summ = layer_summary(w, pheads, tens)
    assert "1" in summ["proj_moe_layers"]
    assert set(summ["proj_moe_layers"]["1"]) == {"shexp", "latent"}


def test_nemochonk_writer_candidates_and_screen_writers_proj(tmp_path):
    gguf_path = _write_synthetic_nemochonk_gguf(tmp_path / "mini.gguf", d=32)
    w = Weights(gguf_path)
    session = SimpleNamespace(weights=w)

    cands = writer_candidates(session, select_layer=3, kinds=LAYER_KINDS, include_heads_on=[1])
    labels = [r["label"] for r in cands]
    assert labels == [
        "0:attn", "0:ffn",
        "1:attn", "1:H0", "1:H1", "1:H2", "1:H3", "1:shexp", "1:latent",
        "2:attn",
    ]

    # Mock Setup to exercise screen_writers_proj end-to-end without llama.cpp
    rng = np.random.default_rng(11)
    dirs = {L: rng.standard_normal(32).astype(np.float32) for L in range(4)}
    ds = SimpleNamespace(name="ref", raw=dirs, meta={})
    builder = ProjBuilder(w, {"ref": ds}, direction_layer="own")
    r3 = dirs[3] / np.linalg.norm(dirs[3])

    class FakeTmp:
        from contextlib import contextmanager

        @contextmanager
        def use(self, tens):
            yield tens

    base_a = np.array([10.0, 10.0], np.float32)
    base_b = np.array([0.0, 0.0], np.float32)
    base_b_res = [np.zeros((1, 32), np.float32), np.zeros((1, 32), np.float32)]

    # Make blk.1.ffn_latent_up.weight drop A by 6.0, blk.1.ffn_down_shexp by 3.0, others by 1.0
    effects = {"blk.1.ffn_latent_up.weight": 6.0, "blk.1.ffn_down_shexp.weight": 3.0}

    def fake_measure(tens):
        name = next(iter(tens))
        drop = effects.get(name, 1.0)
        return {
            "A": {3: base_a - drop},
            "B": {3: base_b.copy()},
            "B_resid": {3: base_b_res},
        }

    st = SimpleNamespace(
        primary=3,
        score_layers=[3],
        ds=ds,
        builder=builder,
        tmp=FakeTmp(),
        base={"A": {3: base_a}, "B": {3: base_b}, "B_resid": {3: base_b_res}},
        scorer=SimpleNamespace(r={3: r3}),
        measure=fake_measure,
    )
    res = screen_writers_proj(session, st, kinds=LAYER_KINDS)
    assert res["rows"][0]["label"] == "1:latent" and res["rows"][0]["effect"] == pytest.approx(6.0)
    assert res["rows"][1]["label"] == "1:shexp" and res["rows"][1]["effect"] == pytest.approx(3.0)
    assert len(res["rows"]) == 6  # 0:attn, 0:ffn, 1:attn, 1:shexp, 1:latent, 2:attn


# --- 3. Multi-shard split GGUF exact same-size in-place baking ------------------------------------

def _write_mini_lora(path: Path, tensors: dict[str, tuple[np.ndarray, np.ndarray]]) -> Path:
    w = GGUFWriter(str(path), arch="nemochonk")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", 1.0)
    for name, (A, B) in sorted(tensors.items()):
        w.add_tensor(f"{name}.lora_a", A.astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
        w.add_tensor(f"{name}.lora_b", B.astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _write_two_shard_gguf(dir_path: Path, stem: str = "nemo-Q8") -> tuple[Path, Path, dict[str, np.ndarray]]:
    from gne.quant import quantize

    rng = np.random.default_rng(77)
    s1 = dir_path / f"{stem}-00001-of-00002.gguf"
    s2 = dir_path / f"{stem}-00002-of-00002.gguf"
    weights = {
        "blk.0.attn_output.weight": (rng.standard_normal((32, 32)) * 0.25).astype(np.float32),
        "blk.0.ffn_down.weight": (rng.standard_normal((32, 64)) * 0.25).astype(np.float32),
        "blk.1.ffn_latent_up.weight": (rng.standard_normal((32, 32)) * 0.25).astype(np.float32),
        "blk.1.ffn_down_shexp.weight": (rng.standard_normal((32, 32)) * 0.25).astype(np.float32),
    }

    w1 = GGUFWriter(str(s1), arch="nemochonk")
    w1.add_uint16("split.no", 0)
    w1.add_uint16("split.count", 2)
    w1.add_int32("split.tensors.count", 4)
    # Shard 1: BF16 tensors (matching NemoChonk UD-Q8_K_XL writers)
    bf16_a = np.frombuffer(quantize(weights["blk.0.attn_output.weight"], GGMLQuantizationType.BF16), dtype=np.uint8).reshape(32, 64)
    bf16_f = np.frombuffer(quantize(weights["blk.0.ffn_down.weight"], GGMLQuantizationType.BF16), dtype=np.uint8).reshape(32, 128)
    w1.add_tensor("blk.0.attn_output.weight", bf16_a, raw_dtype=GGMLQuantizationType.BF16)
    w1.add_tensor("blk.0.ffn_down.weight", bf16_f, raw_dtype=GGMLQuantizationType.BF16)
    w1.write_header_to_file()
    w1.write_kv_data_to_file()
    w1.write_tensors_to_file()
    w1.close()

    w2 = GGUFWriter(str(s2), arch="nemochonk")
    w2.add_uint16("split.no", 1)
    w2.add_uint16("split.count", 2)
    w2.add_int32("split.tensors.count", 4)
    # Shard 2: F16 tensors
    w2.add_tensor("blk.1.ffn_latent_up.weight", weights["blk.1.ffn_latent_up.weight"].astype(np.float16))
    w2.add_tensor("blk.1.ffn_down_shexp.weight", weights["blk.1.ffn_down_shexp.weight"].astype(np.float16))
    w2.write_header_to_file()
    w2.write_kv_data_to_file()
    w2.write_tensors_to_file()
    w2.close()
    return s1, s2, weights


def test_bake_lora_inplace_split_gguf_exact_same_size(tmp_path):
    from gne.quant import dequantize

    s1, s2, _ = _write_two_shard_gguf(tmp_path)
    orig_fg = FastGGUF(s1)
    orig_map = {
        t.name: (t.data.astype(np.float32).copy() if t.data.dtype != np.uint8 else dequantize(t.data, t.tensor_type))
        for t in orig_fg.tensors
    }
    del orig_fg

    rng = np.random.default_rng(5)
    # Edit one BF16 tensor in shard 1 (blk.0.attn_output) and one F16 tensor in shard 2 (blk.1.ffn_latent_up)
    A0 = (rng.standard_normal((1, 32)) * 0.2).astype(np.float32)
    B0 = (rng.standard_normal((32, 1)) * 0.2).astype(np.float32)
    A1 = (rng.standard_normal((1, 32)) * 0.2).astype(np.float32)
    B1 = (rng.standard_normal((32, 1)) * 0.2).astype(np.float32)
    lora_path = _write_mini_lora(tmp_path / "stage1.lora.gguf", {
        "blk.0.attn_output.weight": (A0, B0),
        "blk.1.ffn_latent_up.weight": (A1, B1),
    })

    dst_stem = tmp_path / "baked.gguf"
    rep = bake_lora_inplace(s1, [(lora_path, 2.0)], dst_stem)

    assert rep["is_split"] is True
    assert rep["delta_bytes"] == 0
    assert rep["part_delta_bytes"] == [0, 0]
    assert len(rep["parts"]) == 2
    assert len(rep["sha256_parts"]) == 2
    assert rep["edited_tensors"] == 2
    assert rep["qtypes"] == ["BF16", "F16"]
    assert rep["min_kept"] > 0.99
    assert len(rep["edited_shards"]) == 2

    baked_fg = FastGGUF(rep["dst"])
    baked_map = {
        t.name: (t.data.astype(np.float32).copy() if t.data.dtype != np.uint8 else dequantize(t.data, t.tensor_type))
        for t in baked_fg.tensors
    }
    del baked_fg

    # Edited tensors match W + 2 * B @ A (BF16 tolerance ~5e-3, F16 ~2e-3)
    np.testing.assert_allclose(baked_map["blk.0.attn_output.weight"], orig_map["blk.0.attn_output.weight"] + 2.0 * (B0 @ A0), atol=6e-3)
    np.testing.assert_allclose(baked_map["blk.1.ffn_latent_up.weight"], orig_map["blk.1.ffn_latent_up.weight"] + 2.0 * (B1 @ A1), atol=2e-3)
    # Untouched tensors on BOTH shards are bit-identical
    np.testing.assert_array_equal(baked_map["blk.0.ffn_down.weight"], orig_map["blk.0.ffn_down.weight"])
    np.testing.assert_array_equal(baked_map["blk.1.ffn_down_shexp.weight"], orig_map["blk.1.ffn_down_shexp.weight"])


def test_bake_lora_inplace_split_gguf_rollback_on_abort(tmp_path):
    s1, _s2, _ = _write_two_shard_gguf(tmp_path)
    # Tiny dW that vanishes in F16 or force min_kept_abort=1.01 to trigger abort
    A = np.ones((1, 32), np.float32) * 0.1
    B = np.ones((32, 1), np.float32) * 0.1
    lora_path = _write_mini_lora(tmp_path / "abort.lora.gguf", {"blk.1.ffn_latent_up.weight": (A, B)})

    dst = tmp_path / "should-not-exist.gguf"
    with pytest.raises(GneError) as ei:
        bake_lora_inplace(s1, [(lora_path, 1.0)], dst, min_kept_abort=1.01)
    assert ei.value.code == "BAKE_LOW_KEEP"
    assert not (tmp_path / "should-not-exist-00001-of-00002.gguf").exists()
    assert not (tmp_path / "should-not-exist-00002-of-00002.gguf").exists()
