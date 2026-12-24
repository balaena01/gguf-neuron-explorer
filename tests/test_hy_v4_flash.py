"""Hy4.1-flash (hy_v4_flash arch) pre-flight tests:
1. GGML_TYPE_F8_E4M3 (type=43) fallback in quant.py & 2-shard GGUF (00001 body + 00002 Engram F8_E4M3).
2. arch_info, n_main (excluding NextN), Weights.latent_up_name (ffn_routed_up), post_attention_norm / post_ffw_norm.
3. ProjBuilder (attn / ffn / shexp / latent + post-norm correction + QR orthonormalization), export_proj_lora,
   and split in-place bake (only shard 00001 touched, shard 00002 Engram byte-identical).
4. hc_write_coefs with hy_v4_flash's hc_attn_out-{L} and engram_out-{L}.
5. Hy4.1-flash chat_template (<think:6124c78e> / </think:6124c78e> & reasoning_effort='no_think').
"""
from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter

from gne.engine import render_template
from gne.gguf_fast import FastGGUF
from gne.headproj import ProjBuilder, ProjHead, export_proj_lora, layer_summary
from gne.inplace_bake import bake_lora_inplace
from gne.postnorm import corrected_dir, writer_side
from gne.quant import block_sizes, qtype_of
from gne.steer import Recipe, parse_unit
from gne.think import ThinkFormat, ThinkMarks, _hy_think_tokens, template_thinks, thinks_by_default
from gne.unitwrites import hc_write_coefs, writer_candidates
from gne.weights import Weights


HY4_MINI_TEMPLATE = (
    "{%- set HYTK = ':6124c78e' %}"
    "{%- set hy_start_token = '<｜hy_start{}｜>'.format(HYTK) %}"
    "{%- set hy_middle_token = '<｜hy_middle{}｜>'.format(HYTK) %}"
    "{%- set hy_end_token = '<｜hy_end{}｜>'.format(HYTK) %}"
    "{%- set think_begin_token = '<think{}>'.format(HYTK) %}"
    "{%- set think_end_token = '</think{}>'.format(HYTK) %}"
    "{%- if not reasoning_effort is defined %}{%- set reasoning_effort = 'high' %}{%- endif %}"
    "{%- for m in messages %}{{ hy_start_token ~ m['role'] ~ hy_middle_token ~ m['content'] ~ hy_end_token }}{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{%- if reasoning_effort == 'no_think' %}"
    "{{ hy_start_token ~ 'assistant' ~ hy_middle_token ~ think_begin_token ~ think_end_token }}"
    "{%- else %}"
    "{{ hy_start_token ~ 'assistant' ~ hy_middle_token ~ think_begin_token }}"
    "{%- endif %}"
    "{%- endif %}"
)


def _write_raw_shard2_f8_e4m3(path: Path, n_rows: int = 32, dim: int = 16, total_tensors: int = 0) -> bytes:
    """Write a minimal valid GGUF v3 shard 00002 containing 1 tensor `per_layer_token_embd.weight`
    with raw type=43 (GGML_TYPE_F8_E4M3)."""
    buf = bytearray()

    def w_str(s: str):
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 1, 3))  # ver=3, n_tensors=1, n_kv=3
    # split.no = 1 (uint16 = type 2), split.count = 2 (uint16), split.tensors.count = total_tensors (uint32 = type 4)
    w_str("split.no")
    buf.extend(struct.pack("<IH", 2, 1))
    w_str("split.count")
    buf.extend(struct.pack("<IH", 2, 2))
    w_str("split.tensors.count")
    buf.extend(struct.pack("<II", 4, int(total_tensors)))

    # Tensor info: per_layer_token_embd.weight, dims=[dim, n_rows], type=43, offset=0
    w_str("per_layer_token_embd.weight")
    buf.extend(struct.pack("<IQQ", 2, dim, n_rows))
    buf.extend(struct.pack("<IQ", 43, 0))

    # Align to 32 bytes
    pad = (-len(buf)) % 32
    buf.extend(b"\x00" * pad)
    payload = bytes((i * 17 + 3) % 256 for i in range(dim * n_rows))
    buf.extend(payload)
    path.write_bytes(bytes(buf))
    return bytes(buf)


def _write_synthetic_hy4_split_gguf(tmp_path: Path, *, d: int = 32) -> tuple[Path, Path, bytes]:
    """4-block (3 main + 1 NextN) mini hy_v4_flash split GGUF:
    - L0: MLA attn (4 heads x hd=8 -> 32) + dense FFN (64) + RMS post-norms
    - L1: MLA attn (8 heads x hd=8 -> 64) + LatentMoE (ffn_routed_up 16, ffn_down_shexp 16, ffn_down_exps) + Engram
    - L2: MLA attn (8 heads x hd=8 -> 64) + LatentMoE
    - L3: NextN layer (nextn.eh_proj.weight)
    - Shard 2: per_layer_token_embd.weight (F8_E4M3 = type 43)
    """
    p1 = tmp_path / "mini-hy4-00001-of-00002.gguf"
    p2 = tmp_path / "mini-hy4-00002-of-00002.gguf"
    rng = np.random.default_rng(42)

    w = GGUFWriter(str(p1), arch="hy_v4_flash")
    w.add_name("Hy4.1-flash-Mini")
    w.add_uint32("hy_v4_flash.block_count", 4)
    w.add_uint32("hy_v4_flash.nextn_predict_layers", 1)
    w.add_uint32("hy_v4_flash.embedding_length", d)
    w.add_uint32("hy_v4_flash.feed_forward_length", 64)
    w.add_array("hy_v4_flash.attention.head_count", [4, 8, 8, 4])
    w.add_uint32("hy_v4_flash.attention.head_count_kv", 1)
    w.add_uint32("hy_v4_flash.expert_count", 4)
    w.add_uint32("hy_v4_flash.expert_used_count", 2)
    w.add_uint32("hy_v4_flash.expert_gating_func", 2)
    w.add_bool("hy_v4_flash.expert_weights_norm", True)
    w.add_uint32("hy_v4_flash.hyper_connection.count", 4)
    w.add_array("hy_v4_flash.ple.layers", [1])
    w.add_float32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_string("tokenizer.chat_template", HY4_MINI_TEMPLATE)
    w.add_uint16("split.no", 0)
    w.add_uint16("split.count", 2)

    n_tensors = 0

    def add_f32(name: str, shape: tuple[int, ...], scale: float = 0.2):
        nonlocal n_tensors
        arr = (rng.standard_normal(shape) * scale).astype(np.float32)
        w.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)
        n_tensors += 1

    def add_ones(name: str, shape: tuple[int, ...]):
        nonlocal n_tensors
        arr = (1.0 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        w.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)
        n_tensors += 1

    add_f32("token_embd.weight", (64, d))
    add_ones("output_norm.weight", (d,))
    add_f32("output.weight", (64, d))

    # L0: dense
    add_f32("blk.0.attn_q_a.weight", (16, d))
    add_f32("blk.0.attn_output.weight", (d, 32))
    add_ones("blk.0.post_attention_norm.weight", (d,))
    add_f32("blk.0.ffn_down.weight", (d, 64))
    add_ones("blk.0.post_ffw_norm.weight", (d,))

    # L1, L2: LatentMoE + shared
    for L in (1, 2):
        add_f32(f"blk.{L}.attn_q_a.weight", (16, d))
        add_f32(f"blk.{L}.attn_output.weight", (d, 64))
        add_ones(f"blk.{L}.post_attention_norm.weight", (d,))
        add_f32(f"blk.{L}.ffn_down_exps.weight", (4, 16, 16))
        add_f32(f"blk.{L}.ffn_routed_up.weight", (d, 16))
        add_f32(f"blk.{L}.ffn_down_shexp.weight", (d, 16))
        add_ones(f"blk.{L}.post_ffw_norm.weight", (d,))
        if L == 1:
            add_f32(f"blk.{L}.engram_pre_gamma.weight", (d,))

    # L3: NextN
    add_f32("blk.3.attn_q_a.weight", (16, d))
    add_f32("blk.3.attn_output.weight", (d, 32))
    add_f32("blk.3.nextn.eh_proj.weight", (d, 2 * d))

    w.add_uint32("split.tensors.count", n_tensors + 1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    raw_p2 = _write_raw_shard2_f8_e4m3(p2, n_rows=32, dim=16, total_tensors=n_tensors + 1)
    return p1, p2, raw_p2


def test_f8_e4m3_quant_fallback():
    q = qtype_of(43)
    assert q.value == 43
    assert "F8_E4M3" in q.name
    assert block_sizes(q) == (1, 1)


def test_hy4_split_gguf_arch_proj_and_inplace_bake(tmp_path):
    p1, p2, raw_p2 = _write_synthetic_hy4_split_gguf(tmp_path, d=32)

    fg = FastGGUF(p1)
    assert fg.is_split and len(fg.parts) == 2
    assert any(t.name == "per_layer_token_embd.weight" and t.tensor_type.value == 43 for t in fg.tensors)

    w = Weights(p1)
    assert w.n_main == 3  # L3 is NextN
    ai = w.arch
    assert ai.arch == "hy_v4_flash" and ai.hc_streams == 4
    assert ai.layers[0].mixer == "attention" and ai.layers[0].n_head == 4 and ai.layers[0].head_dim == 8
    assert ai.layers[0].ffn == "dense"
    assert ai.layers[0].post_norm_mixer == "post_attention_norm"
    assert ai.layers[0].post_norm_ffn == "post_ffw_norm"
    assert ai.layers[1].n_head == 8 and ai.layers[1].head_dim == 8 and ai.layers[1].ffn == "moe+shared"
    assert ai.layers[1].has_ple is True and ai.layers[2].has_ple is False
    assert w.latent_up_name(1) == "blk.1.ffn_routed_up.weight"
    assert w.latent_up(1).shape == (32, 16)
    assert writer_side("blk.1.ffn_routed_up.weight") == "ffn"

    # writer_candidates enumerates layer_attn, layer_mlp (L0), layer_shexp (L1/L2), layer_latent (L1/L2)
    fake_sess = SimpleNamespace(weights=w)
    cands = writer_candidates(fake_sess, select_layer=3)
    labels = [c["label"] for c in cands]
    assert "0:attn" in labels and "0:ffn" in labels
    assert "1:attn" in labels and "1:shexp" in labels and "1:latent" in labels
    assert "2:latent" in labels and all(not lb.startswith("3:") for lb in labels)

    # ProjBuilder with post-norm correction & QR orthonormalization across 2 directions on L1:latent & L1:shexp
    rng = np.random.default_rng(99)
    d1_raw = {L: rng.standard_normal(32).astype(np.float32) for L in range(3)}
    d2_raw = {L: (0.7 * d1_raw[L] + 0.3 * rng.standard_normal(32)).astype(np.float32) for L in range(3)}
    ds_map = {
        "stage1": SimpleNamespace(name="stage1", raw=d1_raw),
        "stage2": SimpleNamespace(name="stage2", raw=d2_raw),
    }
    heads = [
        ProjHead(1, -1, 1.0, "stage1", kind="latent"),
        ProjHead(1, -1, 0.8, "stage2", kind="latent"),
        ProjHead(1, -1, 1.0, "stage1", kind="shexp"),
        ProjHead(0, -1, 1.0, "stage1", kind="attn"),
    ]
    pb = ProjBuilder(w, ds_map, correction=True, orthonormalize=True)
    tens = pb.tensors(heads)
    assert "blk.1.ffn_routed_up.weight" in tens
    assert "blk.1.ffn_down_shexp.weight" in tens
    assert "blk.0.attn_output.weight" in tens

    # Verify post-norm correction used v = normalize(gamma * r_hat) on L1:shexp (rank-1)
    A_sh, B_sh = tens["blk.1.ffn_down_shexp.weight"]
    W_sh = w.shexp_down(1).astype(np.float64)
    v_exp = corrected_dir(w, 1, d1_raw[1], "ffn", correction=True).astype(np.float64)
    np.testing.assert_allclose((B_sh @ A_sh), -np.outer(v_exp, v_exp @ W_sh), atol=1e-5)

    summ = layer_summary(w, heads, tens)
    assert summ["proj_moe_layers"]["1"]["latent"]["rank"] == 2
    assert summ["proj_moe_layers"]["1"]["shexp"]["rank"] == 1

    # Export LoRA & in-place bake into split GGUF without touching shard 00002
    lora_path = tmp_path / "hy4_test.lora.gguf"
    units = [parse_unit(sp) for sp in ("1:latent:s1@stage1", "1:latent:s0.8@stage2", "1:shexp:s1@stage1", "0:attn:s1@stage1")]
    rec = Recipe(units, w.meta.model_id, name="hy4-test", default_direction="stage1")
    export_proj_lora(w, rec, lora_path, ds_map, correction=True, orthonormalize=True)
    rep = bake_lora_inplace(p1, [(lora_path, 1.0)], dst_gguf=None, in_place=True)
    assert rep["delta_bytes"] == 0
    assert rep["min_kept"] > 0.999
    assert p2.read_bytes() == raw_p2  # Engram shard 00002 is untouched


def test_hc_write_coefs_hy4_attn_out_and_engram_out():
    rng = np.random.default_rng(7)
    T, HC, D = 5, 4, 16
    prev = rng.standard_normal((T, HC, D)).astype(np.float64)
    eng = prev + 0.1 * rng.standard_normal((T, HC, D)).astype(np.float64)
    y_attn = rng.standard_normal((T, D)).astype(np.float64)
    y_ffn = rng.standard_normal((T, D)).astype(np.float64)
    wa = rng.uniform(0.2, 1.5, size=(T, HC))
    wm = rng.uniform(0.2, 1.5, size=(T, HC))
    mid = eng + wa[:, :, None] * y_attn[:, None, :]
    out = mid + wm[:, :, None] * y_ffn[:, None, :]

    got = {
        "hc_streams-0": prev.reshape(T * HC, D).astype(np.float32),
        "engram_out-1": eng.reshape(T * HC, D).astype(np.float32),
        "hc_attn_out-1": mid.reshape(T * HC, D).astype(np.float32),
        "hc_streams-1": out.reshape(T * HC, D).astype(np.float32),
        "attn_out-1": y_attn.astype(np.float32),
        "ffn_out-1": y_ffn.astype(np.float32),
    }
    ca, cm, chk_a, chk_m = hc_write_coefs(got, 1, np.arange(T), HC, "attn_out-1", ple=True)
    np.testing.assert_allclose(ca, wa.mean(axis=1), atol=1e-4)
    np.testing.assert_allclose(cm, wm.mean(axis=1), atol=1e-4)
    assert chk_a[0] < 1e-4 and chk_a[1] > 0.9999
    assert chk_m[0] < 1e-4 and chk_m[1] > 0.9999


def test_hy4_chat_template_and_think_format():
    assert _hy_think_tokens(HY4_MINI_TEMPLATE) == ("<think:6124c78e>", "</think:6124c78e>")
    assert template_thinks(HY4_MINI_TEMPLATE) is True
    assert thinks_by_default(HY4_MINI_TEMPLATE) is True

    msgs = [{"role": "user", "content": "Hello"}]
    s_no = render_template(HY4_MINI_TEMPLATE, msgs, enable_thinking=False)
    assert s_no.endswith("<think:6124c78e></think:6124c78e>")

    s_yes = render_template(HY4_MINI_TEMPLATE, msgs, enable_thinking=True)
    assert s_yes.endswith("<think:6124c78e>")

    s_low = render_template(HY4_MINI_TEMPLATE, msgs, enable_thinking=True, reasoning_effort="low")
    assert s_low.endswith("<think:6124c78e>")

    # ThinkFormat & ThinkMarks with fake engine
    vocab = {"<think:6124c78e>": 100, "</think:6124c78e>": 101, "Plan": 102, "Ans": 103, "\n": 104}
    inv = {v: k for k, v in vocab.items()}

    class FakeEng:
        chat_template = HY4_MINI_TEMPLATE

        def tokenize(self, txt, parse_special=True):
            return [vocab[txt]] if txt in vocab else [999, 998]

        def token_text(self, tid, special=True):
            return inv.get(int(tid), "")

        def detokenize(self, tids):
            return "".join(inv.get(int(t), "") for t in tids)

        def is_eog(self, tid):
            return int(tid) == 2

    eng = FakeEng()
    fmt = ThinkFormat(eng)
    assert fmt.name == "hy" and fmt.open_id == 100 and fmt.close_id == 101
    assert fmt.split([102, 101, 104, 103, 2]) == (1, 3)
    assert fmt.answer_text("Plan</think:6124c78e>\nAns") == "Ans"

    marks = ThinkMarks(eng)
    rendered = marks.render(eng, [102, 101, 104, 103, 2])
    assert rendered == "<think>\nPlan</think>\n\nAns"
