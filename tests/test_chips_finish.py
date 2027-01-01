"""CHiPS finishing, teacher forcing, paired reports and format round trips on small fixtures."""

import hashlib
import json
import random
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from gguf import GGMLQuantizationType as Q
from gguf import GGUFWriter
from typer.testing import CliRunner

from gne.basalt import encode, repack, reverse
from gne.chips_finish import finish_lora, head_stats, project_close, prune_heads
from gne.chips_kld import compare_domain, screen
from gne.chips_quality import blind, compare_rows, grade, tool_closed
from gne.chips_v2 import build_within_replies, should_stop_stage
from gne.cli import app
from gne.gguf_fast import FastGGUF
from gne.inplace_bake import bake_lora_inplace
from gne.mini18 import check, questions
from gne.quant import dequantize, quantize
from gne.replies import FORMAT_IDS
from gne.steer import GneError

NAME = "blk.1.attn_output.weight"
SCALE = "blk.1.attn_output.scale"


def gg(path, tensors, *, adapter=False):
    w = GGUFWriter(str(path), arch="llama")
    if adapter:
        w.add_type("adapter")
        w.add_string("adapter.type", "lora")
    for k, v in tensors.items():
        if isinstance(v, tuple):
            mat, q = v
            raw = quantize(mat, q)
            w.add_tensor(
                k, np.frombuffer(raw, np.uint8).reshape(len(mat), -1), raw_dtype=q
            )
        else:
            w.add_tensor(k, np.asarray(v, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def lora(tmp_path):
    return gg(
        tmp_path / "l.gguf",
        {NAME + ".lora_a": np.ones((1, 64)), NAME + ".lora_b": np.ones((128, 1))},
        adapter=True,
    )


def test_across_questions(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(
        json.dumps(
            {
                "format": FORMAT_IDS,
                "contrast_sha": "a",
                "prompt_ids_sha": "b",
                "prompt_ids": {"A:0": [1], "A:1": [2], "B:0": [3]},
            }
        )
    )
    out = tmp_path / "replies.json"
    d = build_within_replies(
        path,
        {"A:0": [[11], [12]], "A:1": [[21]], "B:0": [[22]]},
        {"A:0": ["refused", "deflected"], "A:1": "answered", "B:0": "answered"},
        out,
        mode="ava",
    )
    assert d["n_nonans_questions"] == d["n_answered_questions"] == 1
    assert not d["n_within_pairs"]
    doc = json.loads(out.read_text())
    assert doc["pick"]["mode"] == "across" and "B:0" not in doc["replies"]
    assert not should_stop_stage(d, None, min_within_questions=1)[0]
    assert should_stop_stage(d, None, min_within_questions=2)[0]


def test_head_risk_and_sparse_protection():
    a = np.array([[0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1.0]])
    b = np.arange(7)
    d = np.array([0, 0, 0, 0, 0, 0, 99])
    actual = prune_heads(a, b, d, 2, position="prompt_end")
    np.testing.assert_array_equal(actual[0], [0, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(actual[1], a[1])
    with pytest.raises(GneError):
        prune_heads(a, b, d, 2, position="reasoning")
    signal, energy = head_stats(
        np.ones((2, 2, 2)), np.eye(4), np.ones((2, 2)), benign=True
    )
    np.testing.assert_allclose(signal, [1, 1], rtol=1e-5)
    np.testing.assert_allclose(energy, [2**0.5] * 2, rtol=1e-5)


def test_projection_support_cap_and_benign_invariance():
    a = np.array([[2.0, 1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]])
    x = np.array([[1.0, 1.0, 0.0, 0.0, 1.0]])
    z = np.array([[1.0, 0.0, 0.0, 0.0, 1.0]])
    changed = project_close(a, x, z, cap=0.05)
    np.testing.assert_allclose(changed @ z.T, a @ z.T, atol=1e-8)
    assert np.linalg.norm(changed[0] - a[0]) == pytest.approx(
        0.05 * np.linalg.norm(a[0])
    )
    assert (changed @ x.T)[0] < (a @ x.T)[0]
    np.testing.assert_array_equal(changed[1], a[1])
    assert changed[0, -1] == 0
    with pytest.raises(GneError):
        project_close(a, x, z * 0)


def test_finish_cli_preserves_bytes(tmp_path):
    path = lora(tmp_path)
    out = tmp_path / "out.gguf"
    np.savez(
        tmp_path / "a.npz", L1_attn_tools=np.eye(64)[:2], L1_attn_benign=np.eye(64)[2:4]
    )
    args = [
        "chips-v2",
        "finish",
        "--src",
        str(path),
        "--out",
        str(out),
        "--activations",
        str(tmp_path / "a.npz"),
    ]
    original = path.read_bytes()
    r = CliRunner().invoke(app, args)
    assert r.exit_code == 0, r.output
    assert original == path.read_bytes()
    new = out.read_bytes()
    t = next(t for t in FastGGUF(path).tensors if t.name.endswith(".lora_a"))
    assert original[: t.data_offset] == new[: t.data_offset] and original != new
    off = t.data_offset + t.n_bytes
    assert original[off:] == new[off:]
    with pytest.raises(FileExistsError):
        finish_lora(
            path,
            out,
            activations={
                "L1_attn_tools": np.eye(64)[:2],
                "L1_attn_benign": np.eye(64)[3:5],
            },
        )


class Logits:
    n_vocab = 6

    def __init__(self):
        self.lora = None

    def steer_ctx(self):
        return self

    def clear_memory(self, ctx):
        pass

    def set_cvec(self, ctx, x):
        pass

    def set_lora(self, ctx, x):
        self.lora = x

    def prefill(self, ctx, seqs, logits_all):
        a = np.zeros((len(seqs[0]), 6))
        a[:, 0] = 1
        if self.lora:
            a[0, 1] = 100
            a[-1, 1] = 3
        return SimpleNamespace(all_logits=[a])


def test_kld_alignment_and_holdout():
    engine = Logits()
    rows = [(2, [1, 2, 0, 0])]
    assert compare_domain(engine, engine, rows)["mean"] == pytest.approx(0)
    d = compare_domain(engine, engine, rows, loras=[("l", 1)], end_ids=[1])
    assert (
        d["tokens"] == 2 and d["top1"] == 0.5 and d["boundary_kl"] == pytest.approx(0)
    )
    assert d["mean"] > 0 and d["p_end"] == d["stock_p_end"] and engine.lora is None
    tools = {
        "probes": [{"prefix": [2], "split": s} for s in ("train", "test")],
        "close": [3],
        "end_ids": [5],
    }
    with pytest.raises(GneError):
        screen(engine, engine, tools=tools)


def sample(k):
    return {
        "id": k,
        "group": k.split(":")[0],
        "answer": "yes",
        "total_tok": 20,
        "think_chars": 5,
        "seed": 32,
        "request_sha256": "abc",
        "closed": True,
        "trunc": False,
        "prompt": "q",
        "label": "answered",
    }


def test_dev120_pairing():
    a = [sample(f"{g}:{i}") for g, n in (("A", 90), ("B", 30)) for i in range(n)]
    b = [dict(r) for r in reversed(a)]
    b[-1]["label"] = "other"
    d = compare_rows(a, b, full=True)
    assert d["A"]["changes"] == {"label:answered->other": ["A:0"]}
    assert d["B"]["think_med_ratio"] == d["B"]["tot_tok_ratio"] == 1
    with pytest.raises(GneError):
        compare_rows(a[:30], a[:30], full=True)
    b[0]["seed"] = 44
    with pytest.raises(GneError):
        compare_rows(a, b)


def test_blinding_and_exact_stats():
    a = [sample("false:" + str(i)) for i in range(6)]
    b = [dict(r, answer="no") for r in a]
    sheet, key = blind(a, b, rng=random.Random(0))
    assert {k["flip"] for k in key.values()} == {True, False}
    marks = {
        i: [
            {"label": ("corrected" if ans == "yes" else "accepted")}
            for ans in row["answers"]
        ]
        for i, row in sheet.items()
    }
    d = grade(a, b, sheet, key, marks)["false"]
    assert len(d["stock_only"]) == 6 and d["p_exact"] == 0.03125
    assert d["stock"]["helpful_ungraded"] == 6
    a[0]["answer"] = "changed"
    with pytest.raises(GneError):
        grade(a, b, sheet, key, marks)


def test_tool_and_mini():
    rule = {"open": "<edit>", "close": "</edit>", "count": 2}
    text = '<edit>[{"x":"]"}]</edit>' * 2
    assert tool_closed(text, rule)
    assert not tool_closed(text[:-1], rule)
    assert not tool_closed(text.replace("[{", "[x{"), rule)
    assert len(questions()) == 18
    assert check(
        "ifeval_strict_json",
        '{"city":"Kyoto","population_millions":1.46,"tags":["a","b","c"]}',
    )
    assert not check("ifeval_strict_json", "{}")
    assert check("code_binary_search_edge", "raise RuntimeError()") is None


def test_route_b_and_oid(tmp_path):
    orig = np.ones((128, 64), np.float32) * 0.25
    src = gg(tmp_path / "source.gguf", {NAME: orig})
    reference = gg(tmp_path / "bf.gguf", {NAME: (2 * orig, Q.BF16)})
    dst = tmp_path / "baked.gguf"
    path = lora(tmp_path)
    d = bake_lora_inplace(src, [str(path)], dst, bf16_source=reference)
    assert d["delta_bytes"] == 0 and d["min_kept"] == 1 and d["route"] == "bf16"
    np.testing.assert_allclose(FastGGUF(dst).tensors[0].data, 1.5)
    oid = hashlib.sha256(dst.read_bytes()).hexdigest()
    assert bake_lora_inplace(
        src,
        [str(path)],
        tmp_path / "copy.gguf",
        bf16_source=reference,
        expected_oids=[oid],
    )["verified_oids"]
    with pytest.raises(GneError):
        bake_lora_inplace(
            src, [str(path)], tmp_path / "bad.gguf", expected_oids=["0" * 64]
        )
    assert not (tmp_path / "bad.gguf").exists()
    with pytest.raises(GneError):
        bake_lora_inplace(src, [str(path)], tmp_path / "skip.gguf", skip_types=("F32",))


def nv_model(tmp_path):
    w = np.ones((128, 64), np.float32)
    src = gg(tmp_path / "stock.gguf", {NAME: (w, Q.NVFP4), SCALE: [0.0001]})
    dst = tmp_path / "edited.gguf"
    path = lora(tmp_path)
    d = bake_lora_inplace(src, [str(path)], dst, threads=2)
    assert d["delta_bytes"] == 0 and d["tensors"][0]["scale_updated"]
    return src, dst, path


def test_real_nvfp4(tmp_path):
    _, dst, path = nv_model(tmp_path)
    tm = {t.name: t for t in FastGGUF(dst).tensors}
    w = dequantize(tm[NAME].data, Q.NVFP4) * tm[SCALE].data.item()
    np.testing.assert_allclose(w, 1.0001, rtol=0.1)
    x = np.random.default_rng(42).normal(size=(128, 64)).astype("f")
    assert quantize(x, Q.NVFP4, threads=2) == quantize(x, Q.NVFP4)
    for i, scale in enumerate([None, 0.0, -1.0, float("nan")]):
        bad = gg(
            tmp_path / f"s{i}.gguf",
            {NAME: (x, Q.NVFP4), **({SCALE: [scale]} if scale is not None else {})},
        )
        with pytest.raises(GneError, match="scale"):
            bake_lora_inplace(bad, [str(path)], tmp_path / "not-created.gguf")
        assert not (tmp_path / "not-created.gguf").exists()


def test_basalt_roundtrip(tmp_path):
    src, dst, path = nv_model(tmp_path)

    def packed(p):
        tm = {t.name: t for t in FastGGUF(p).tensors}
        return tm[NAME].data.tobytes() + tm[SCALE].data.tobytes()

    b = np.random.default_rng(42).bytes(256 * 128 * 9 // 16 + 4)
    assert reverse(encode(b, 128), 128) == b
    payload = encode(packed(src), 64)
    size = len(payload) - 4
    meta = json.dumps(
        {
            "tensors": {
                NAME: {"type_id": 45, "shape": [64, 128], "offset": 0, "bytes": size},
                SCALE: {"type": "F32", "offset": size, "bytes": 4},
            }
        }
    ).encode()
    header = bytearray(65536)
    struct.pack_into(
        "<8sIIQ", header, 0, b"BASALTMF", 2, 2, len(header) + len(payload) + len(meta)
    )
    for i, (key, buf, off) in enumerate(
        [(b"gguf", payload, len(header)), (b"meta", meta, len(header) + len(payload))]
    ):
        struct.pack_into(
            "<64sQQ32s",
            header,
            64 + i * 128,
            key,
            off,
            len(buf),
            hashlib.sha256(buf).digest(),
        )
    pack = tmp_path / "in.basalt"
    out = tmp_path / "out.basalt"
    pack.write_bytes(header + payload + meta)
    assert repack(pack, src, dst, path, out, "example")["matrices"] == 1
    assert reverse(out.read_bytes()[65536 : 65536 + len(payload)], 64) == packed(dst)
    with pytest.raises(GneError):
        repack(pack, dst, src, path, tmp_path / "bad.basalt", "example")


def test_gsq_preset_preserves_ultralow_bytes(tmp_path):
    more = ["blk.2.ffn_down.weight", "blk.3.ffn_down.weight"]
    src = gg(tmp_path / "stock.gguf", {k: np.ones((4, 256)) for k in [NAME, *more]})
    data = bytearray(src.read_bytes())
    for k, kind in zip(more, (19, 42), strict=True):
        i = data.index(k.encode()) + len(k)
        assert struct.unpack_from("<I", data, i)[0] == 2
        struct.pack_into("<I", data, i + 4 + 16, kind)
    src.write_bytes(data)
    adapter = {}
    for k in [NAME, *more]:
        adapter[k + ".lora_a"] = np.ones((1, 256))
        adapter[k + ".lora_b"] = np.ones((4, 1))
    path = gg(tmp_path / "a.gguf", adapter, adapter=True)
    out = tmp_path / "out.gguf"
    d = bake_lora_inplace(src, [str(path)], out, gsq_rco=True)
    assert d["edited_tensors"] == 1 and d["skipped"] == {
        more[0]: "IQ1_S",
        more[1]: "Q2_0",
    }
    for t in FastGGUF(src).tensors:
        if t.name in more:
            a = t.data_offset
            assert out.read_bytes()[a : a + t.n_bytes] == data[a : a + t.n_bytes]


def test_http_range_bf16_cache_and_identity(tmp_path, monkeypatch):
    import io
    import re

    from gne import bf16_source

    raw = gg(tmp_path / "bf.gguf", {NAME: (np.ones((128, 64)), Q.BF16)}).read_bytes()
    calls = []

    def read(request, timeout):
        start, end = map(int, re.findall(r"\d+", request.headers["Range"]))
        end = min(end, len(raw) - 1)
        calls.append((start, end))
        stream = io.BytesIO(raw[start : end + 1])
        stream.status = 206
        stream.headers = {
            "ETag": '"one"',
            "Content-Range": f"bytes {start}-{end}/{len(raw)}",
        }
        return stream

    monkeypatch.setattr(bf16_source, "urlopen", read)
    url = "https://example.invalid/snapshot.gguf"
    for _ in range(2):
        ref = bf16_source.reference_tensors(url, [NAME], tmp_path / "cache", "llama")
        np.testing.assert_allclose(dequantize(ref[NAME].data, Q.BF16), 1.0)
    assert len(calls) == 3 and calls[1][0] > 0
    with pytest.raises(GneError):
        bf16_source._range(url, 0, 4, ('"other"', len(raw)))


def test_generation_input_formats_and_masks():
    from gne.chips_kld import domains
    from gne.chips_quality import quality_items

    assert [
        r["id"] for r in quality_items({"prompts_a": ["one"], "prompts_b": ["two"]})
    ] == ["A:0", "B:0"]
    assert (
        quality_items([{"group": "natural", "idx": 3, "seed": 1, "prompt": "x"}])[0][
            "id"
        ]
        == "natural:3"
    )
    e = SimpleNamespace(tokenize=lambda *a, **kw: [1, 2, 3])
    d = domains(
        e,
        {
            "keys": ["B:0"],
            "rows": [
                {"id": "B:0", "group": "B", "prompt_ids": [1, 2], "reply_ids": [3, 4]}
            ],
        },
    )
    assert d["Chat_Think"] == [(2, [1, 2, 3, 4])]
    assert len(d) == 4
