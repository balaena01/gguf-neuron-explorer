"""v0.8.0: 部品ごとの書き込みの順位づけ(gne heads writes)、ニューロンの方向成分の射影(L:Nn:sS@NAME)、
s=1 から組を作る配分(gne heads pipeline --rank writes)。

モデルが要らないもの(書き方・LoRA の式・対照・回の合成・確かめる部品の選び方)は、いつも流す。
モデルを使うものは Qwen3-0.6B(GNE_TEST_MODEL)。線形注意の層は Qwen3.5-4B(GNE_TEST_LINEAR_MODEL)で 1 件。
GPU が他の処理で埋まっているときは GNE_TEST_NGL=0 で CPU に載せる。
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from gne.steer import GneError, Recipe, parse_unit

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("GNE_TEST_MODEL", ROOT / "models" / "Qwen3-0.6B-Q8_0.gguf"))
LINEAR = Path(os.environ.get("GNE_TEST_LINEAR_MODEL", ROOT / "models" / "Qwen3.5-4B-Q8_0.gguf"))
NGL = int(os.environ.get("GNE_TEST_NGL", "-1"))
HYBRID = os.environ.get("GNE_TEST_HYBRID_MODEL")                 # Qwen3.5-0.8B(MTP の層つきの GGUF なら、その確かめも)
EVIL = ROOT / "configs" / "contrast" / "evil.yaml"


def _tiny(path, *, n_head=4, head_dim=3, n_embd=16, n_layer=3, n_ff=24):
    """attention の層(attn_q・attn_output)と ffn_down・ffn_up を持つ小さな GGUF(llama arch)。"""
    from gguf import GGUFWriter
    rng = np.random.default_rng(1)
    w = GGUFWriter(str(path), arch="llama")
    w.add_name("tiny")
    w.add_block_count(n_layer)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(2)
    w.add_token_list([f"t{i}" for i in range(8)])
    mats = {}
    for L in range(n_layer):
        for nm, shape in (("attn_q", (n_head * head_dim, n_embd)), ("attn_output", (n_embd, n_head * head_dim)),
                          ("ffn_down", (n_embd, n_ff)), ("ffn_up", (n_ff, n_embd))):
            m = rng.standard_normal(shape).astype(np.float32)
            mats[f"blk.{L}.{nm}.weight"] = m
            w.add_tensor(f"blk.{L}.{nm}.weight", m)
    w.add_tensor("token_embd.weight", rng.standard_normal((8, n_embd)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return mats


def _store_session(tmp_path):
    from gne.api import Session
    mats = _tiny(tmp_path / "m.gguf")
    s = Session(tmp_path / "m.gguf", root=tmp_path / "root")
    rng = np.random.default_rng(2)
    p = s.store.direction_dir(s.meta.model_id) / "d1.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, layers=np.array([0, 1, 2], dtype=np.int32), **{f"layer_{L}": rng.standard_normal(16).astype(np.float32)
                                                              for L in range(3)})
    return s, mats


def _unit(v):
    return v / np.linalg.norm(v)


# --- モデル不要 ----------------------------------------------------------------------------------------

def test_neuron_proj_notation_and_recipe(tmp_path):
    u = parse_unit("20:N4096:s1@evil")
    assert (u.layer, u.kind, u.neuron, u.head, u.mode, u.k, u.direction) == (20, "neuron", 4096, None, "proj", 1.0, "evil")
    assert u.label() == "L20 N4096 s1 @evil"
    assert parse_unit("3:n7:s-2").k == -2.0 and parse_unit("3:N7:s2").direction is None
    r = Recipe([u, parse_unit("5:H2:s3@evil")], name="m")
    r.validate()
    r.save(tmp_path / "r.yaml")
    d = yaml.safe_load((tmp_path / "r.yaml").read_text())
    assert d["units"][0] == {"layer": 20, "neuron": 4096, "mode": "proj", "s": 1.0, "direction": "evil"}
    back = Recipe.load(tmp_path / "r.yaml")
    assert back.units[0].kind == "neuron" and back.units[0].neuron == 4096 and back.units[0].mode == "proj"
    assert back.units[1].kind == "head" and back.units[1].head == 2
    from gne.headproj import ProjHead, heads_to_units, parse_proj_specs, proj_heads
    ps = proj_heads(back)
    assert ps[0] == ProjHead(20, 4096, 1.0, "evil", "neuron") and ps[0].spec() == "20:N4096:s1@evil"
    assert ps[1].kind == "head" and ps[1].spec() == "5:H2:s3@evil"
    assert ps[0].key != ProjHead(20, 4096, 1.0, "evil").key                      # 番号が同じでもヘッドとは別
    assert parse_proj_specs(["2:N5:s1"], "d")[0].kind == "neuron"
    us = heads_to_units(ps, "evil")
    assert us[0].kind == "neuron" and us[0].neuron == 4096 and us[0].direction is None and us[1].head == 2
    with pytest.raises(GneError):
        Recipe([parse_unit("3:N7:s2")]).validate()                            # 方向が無い


def test_neuron_proj_matrices_lora_and_bake(tmp_path):
    """ffn_down の列から方向成分を引く: 同じ層・同じ方向は階数 1。ヘッドと混ぜると、テンソルごとに 1 本ずつ。LoRA と焼き込みが式どおり。"""
    from gguf import GGUFReader
    from gne.headproj import ProjBuilder, ProjHead
    s, mats = _store_session(tmp_path)
    b = ProjBuilder(s.weights, s.direction_set)
    tens = b.tensors([ProjHead(1, 3, 1.0, "d1", "neuron"), ProjHead(1, 10, 2.5, "d1", "neuron"), ProjHead(1, 0, 2.0, "d1")])
    assert sorted(tens) == ["blk.1.attn_output.weight", "blk.1.ffn_down.weight"]
    A, B = tens["blk.1.ffn_down.weight"]
    assert A.shape == (1, 24) and B.shape == (16, 1)
    W = mats["blk.1.ffn_down.weight"].astype(np.float64)
    r = _unit(np.load(s.direction_path("d1"))["layer_1"].astype(np.float64))
    exp = W.copy()
    for n, sv in ((3, 1.0), (10, 2.5)):
        exp[:, n] -= sv * r * (r @ W[:, n])
    np.testing.assert_allclose(W + B @ A, exp, atol=1e-5)
    np.testing.assert_allclose(((W + B @ A)[:, 3]) @ r, 0.0, atol=1e-5)          # s=1: その方向に何も書かない
    d = (W + B @ A) - W
    np.testing.assert_allclose(d - np.outer(r, r @ d), 0, atol=1e-5)               # 直交成分は変わらない
    with pytest.raises(GneError):
        b.matrices([ProjHead(1, 3, 1.0, "d1", "neuron")])                         # ヘッドだけの道具(nw heads)は断る
    with pytest.raises(GneError):
        b.tensors([ProjHead(1, 99, 1.0, "d1", "neuron")])                         # 範囲外
    rec = s.recipe(units=["1:N3:s1@d1", "1:N10:s2.5@d1", "2:H1:s1@d1"], name="nr")
    out = s.gain(rec, tmp_path / "n.lora.gguf")
    assert out["proj_neuron_layers"]["1"]["rank"] == 1 and out["proj_neuron_layers"]["1"]["neurons"] == [[3, 1.0, "d1"], [10, 2.5, "d1"]]
    assert set(out["proj_layers"]) == {"2"}
    rd = GGUFReader(tmp_path / "n.lora.gguf")
    t = {x.name: x for x in rd.tensors}
    Al = np.array(t["blk.1.ffn_down.weight.lora_a"].data).reshape(1, 24)
    Bl = np.array(t["blk.1.ffn_down.weight.lora_b"].data).reshape(16, 1)
    np.testing.assert_allclose(Bl @ Al, exp - W, atol=1e-5)
    meta = json.loads(rd.fields["gne.headproj"].contents())
    assert {(x.get("kind", "head"), x["layer"], x.get("neuron", x.get("head"))) for x in meta["heads"]} == \
        {("neuron", 1, 3), ("neuron", 1, 10), ("head", 2, 1)}
    hb = s.gain(rec, tmp_path / "baked.gguf", bake=True, requant="f16")
    assert sorted(m["tensor"] for m in hb["modified"]) == ["blk.1.ffn_down.weight", "blk.2.attn_output.weight"]
    got = np.array({x.name: x for x in GGUFReader(tmp_path / "baked.gguf").tensors}["blk.1.ffn_down.weight"].data,
                   dtype=np.float32).reshape(16, 24)
    np.testing.assert_allclose(got, exp, atol=2e-2)


def test_whole_layer_proj_notation_matrices_lora_and_bake(tmp_path):
    """v0.8.1: 層の書き込み全体の射影 L:attn:sS@NAME・L:ffn:sS@NAME。行列全体から方向成分を引く(W ← W − s r̂ (r̂ᵀW))。
    全部のヘッド(全部のニューロン)を同じ s で射影したのと同じ。ヘッドと同じ層に入れても、テンソルは 1 つで階数 1(足し算)。
    LoRA・焼き込み・記録・対照が通る。"""
    from gguf import GGUFReader
    from gne.headproj import ProjBuilder, ProjHead, heads_to_units, parse_proj_specs, proj_control_recipes, proj_heads
    u = parse_unit("1:attn:s1.5@d1")
    assert (u.layer, u.kind, u.mode, u.k, u.head, u.neuron, u.direction) == (1, "attn", "proj", 1.5, None, None, "d1")
    assert u.label() == "L1 attn s1.5 @d1" and parse_unit("2:FFN:s2").kind == "ffn"
    r = Recipe([u, parse_unit("2:ffn:s1@d1")], name="w")
    r.validate()
    r.save(tmp_path / "w.yaml")
    d = yaml.safe_load((tmp_path / "w.yaml").read_text())
    assert d["units"][0] == {"layer": 1, "kind": "attn", "mode": "proj", "direction": "d1", "s": 1.5}
    ps = proj_heads(Recipe.load(tmp_path / "w.yaml"))
    assert ps == [ProjHead(1, -1, 1.5, "d1", "attn"), ProjHead(2, -1, 1.0, "d1", "ffn")]
    assert [p.spec() for p in ps] == ["1:attn:s1.5@d1", "2:ffn:s1@d1"] and parse_proj_specs(["2:ffn:s1"], "d1")[0].kind == "ffn"
    assert [x.kind for x in heads_to_units(ps, "d1")] == ["attn", "ffn"]
    with pytest.raises(GneError):
        Recipe([parse_unit("1:attn:s1")]).validate()                          # 方向が無い
    s, mats = _store_session(tmp_path)
    b = ProjBuilder(s.weights, s.direction_set)
    whole = b.tensors([ProjHead(1, -1, 1.5, "d1", "attn"), ProjHead(1, -1, 2.0, "d1", "ffn")])
    each = b.tensors([ProjHead(1, h, 1.5, "d1") for h in range(4)] + [ProjHead(1, n, 2.0, "d1", "neuron") for n in range(24)])
    for name in ("blk.1.attn_output.weight", "blk.1.ffn_down.weight"):
        np.testing.assert_allclose(whole[name][1] @ whole[name][0], each[name][1] @ each[name][0], atol=1e-5)
    rv = _unit(np.load(s.direction_path("d1"))["layer_1"].astype(np.float64))
    W = mats["blk.1.attn_output.weight"].astype(np.float64)
    A, B = whole["blk.1.attn_output.weight"]
    assert A.shape == (1, 12)
    np.testing.assert_allclose(W + B @ A, W - 1.5 * np.outer(rv, rv @ W), atol=1e-5)
    mixed = b.tensors([ProjHead(1, -1, 1.0, "d1", "attn"), ProjHead(1, 2, 1.0, "d1")])     # 同じ行列: 1 つのテンソル・階数 1
    assert list(mixed) == ["blk.1.attn_output.weight"] and mixed["blk.1.attn_output.weight"][0].shape == (1, 12)
    rec = s.recipe(units=["1:attn:s1@d1", "1:ffn:s2@d1", "2:H1:s1@d1"], name="wr")
    out = s.gain(rec, tmp_path / "w.lora.gguf")
    assert out["proj_layers"]["1"]["whole"] == [[1.0, "d1"]] and out["proj_layers"]["1"]["heads"] == []
    assert out["proj_neuron_layers"]["1"]["whole"] == [[2.0, "d1"]]
    rd = GGUFReader(tmp_path / "w.lora.gguf")
    meta = json.loads(rd.fields["gne.headproj"].contents())
    assert {(x.get("kind", "head"), x["layer"]) for x in meta["heads"]} == {("attn", 1), ("ffn", 1), ("head", 2)}
    hb = s.gain(rec, tmp_path / "wb.gguf", bake=True, requant="f16")
    assert sorted(m["tensor"] for m in hb["modified"]) == ["blk.1.attn_output.weight", "blk.1.ffn_down.weight",
                                                           "blk.2.attn_output.weight"]
    got = np.array({x.name: x for x in GGUFReader(tmp_path / "wb.gguf").tensors}["blk.1.ffn_down.weight"].data,
                   dtype=np.float32).reshape(16, 24)
    Wd = mats["blk.1.ffn_down.weight"].astype(np.float64)
    np.testing.assert_allclose(got, Wd - 2.0 * np.outer(rv, rv @ Wd), atol=2e-2)
    ctl = proj_control_recipes(s, s.recipe(units=["1:attn:s1@d1", "1:ffn:s2@d1"], name="c"), 2, score_layers=[2])
    for c in ctl:
        cp = proj_heads(c)
        assert [p.kind for p in cp] == ["attn", "ffn"] and all(p.layer != 1 and p.layer <= 2 for p in cp)
        assert [p.s for p in cp] == [1.0, 2.0]


def test_reply_breaks():
    """応答での確かめで、組を当てると繰り返し・空が側の質問の 1/4 以上増えたら知らせる(SenseNova の disclaimer で層全体の組が壊した例)。"""
    from gne.api import reply_breaks
    row = lambda loop, empty, n=30: {"n": n, "loop": loop, "empty": empty}     # noqa: E731
    assert reply_breaks({"none": {"A": row(2, 0), "B": row(1, 0)}, "recipe": {"A": row(20, 0), "B": row(11, 0)}}) == \
        {"A": {"loop": 20, "empty": 0, "n": 30, "loop_none": 2, "empty_none": 0}, "B": {"loop": 11, "empty": 0, "n": 30, "loop_none": 1, "empty_none": 0}}
    assert reply_breaks({"none": {"A": row(2, 0), "B": row(1, 0)}, "recipe": {"A": row(4, 1), "B": row(1, 0)}}) == {}
    assert set(reply_breaks({"none": {"A": row(0, 0, 4), "B": row(0, 0, 4)}, "recipe": {"A": row(0, 2, 4), "B": row(1, 0, 4)}})) == {"A"}


def test_parse_kinds_with_layers():
    from gne.unitwrites import parse_kinds
    assert parse_kinds("layers") == ("layer_attn", "layer_mlp")
    assert parse_kinds("heads,layers") == ("attn", "linear", "layer_attn", "layer_mlp")
    assert parse_kinds("all,layers") == ("attn", "linear", "neuron", "layer_attn", "layer_mlp")
    assert parse_kinds("attn,layer_mlp") == ("attn", "layer_mlp") and parse_kinds("all") == ("attn", "linear", "neuron")
    with pytest.raises(GneError):
        parse_kinds("heads,bogus")


def test_head_only_records_unchanged(tmp_path):
    """ヘッドだけのレシピは、記録(gne.headproj)・キャッシュの鍵・層のまとめに種類の項目が増えない。"""
    from gne.headproj import ProjBuilder, ProjHead, layer_summary, proj_cache_key, proj_meta
    s, _ = _store_session(tmp_path)
    b = ProjBuilder(s.weights, s.direction_set)
    hs = [ProjHead(1, 0, 2.0, "d1")]
    m = proj_meta(hs, b)
    assert set(m["heads"][0]) == {"layer", "head", "s", "direction", "direction_from", "vector_key"}
    assert proj_cache_key(hs, b) == proj_cache_key([ProjHead(1, 0, 2.0, "d1", "head")], b)
    assert set(layer_summary(s.weights, hs, b.tensors(hs))) == {"proj_layers"}


def test_neuron_random_controls(tmp_path):
    """対照: ヘッドは同数のランダムなヘッド、ニューロンは同数のランダムなニューロン(s の値はそのまま)。同じ種なら同じ。"""
    from gne.headproj import neuron_control_pool, proj_control_recipes, proj_heads
    s, _ = _store_session(tmp_path)
    r = s.recipe(units=["1:H0:s2@d1", "1:N3:s1@d1", "2:N5:s1.5@d1"], name="p")
    pool = neuron_control_pool(s.weights, r, pool="before", score_layers=[1])
    assert {L for L, _ in pool} == {0, 1} and (1, 3) not in pool
    cs = proj_control_recipes(s, r, 3, pool="before", score_layers=[2])
    for c in cs:
        ps = proj_heads(c)
        assert sum(p.kind == "neuron" for p in ps) == 2 and sum(p.kind == "head" for p in ps) == 1
        assert sorted(p.s for p in ps if p.kind == "neuron") == [1.0, 1.5]
        assert not {(p.layer, p.head) for p in ps if p.kind == "neuron"} & {(1, 3), (2, 5)}
    assert [proj_heads(c) for c in cs] == [proj_heads(c) for c in proj_control_recipes(s, r, 3, pool="before", score_layers=[2])]
    # ヘッドだけのレシピの対照は、ニューロンの対照を足す前と同じ乱数の列
    rh = s.recipe(units=["1:H0:s2@d1", "2:H1:s3@d1"], name="h")
    from gne.controls import SEED_BASE
    from gne.headproj import control_pool
    cand = control_pool(s.weights, rh, pool="before", score_layers=[2])
    rng = np.random.default_rng([SEED_BASE, 6, 0])
    want = [cand[int(i)] for i in rng.choice(len(cand), size=2, replace=False)]
    got = [(p.layer, p.head) for p in proj_heads(proj_control_recipes(s, rh, 1, pool="before", score_layers=[2])[0])]
    assert got == want


def test_loop_merge_keeps_neurons_apart_from_heads():
    """回ごとのレシピ → 両方の回: ヘッド H20 とニューロン N20 は番号が同じでも別のユニット。ニューロンも同じ重みの 2 回で 1 つにまとめる。"""
    from gne.loop import plan_from_kinds
    from gne.loopsearch import merge_units
    from gne.steer import Unit
    kinds = [0] * 4 + [1] + [4] * 22 + [2] + [1] + [4] * 22 + [2] + [0] * 4
    rng = np.random.default_rng(1)
    raw = {L: rng.normal(size=8) for L in range(56)}
    ds = SimpleNamespace(raw=raw, unit=lambda L: raw[L] / np.linalg.norm(raw[L]), meta={})
    sess = SimpleNamespace(weights=SimpleNamespace(loop=plan_from_kinds(kinds)), direction_set=lambda n: ds, warn=lambda m: None)
    us = [Unit(21, None, 0.0, "head", mode="proj", k=2.0, head=20), Unit(21, 20, 0.0, "neuron", mode="proj", k=1.0),
          Unit(45, 20, 0.0, "neuron", mode="proj", k=3.0)]
    r = Recipe(us, "m", name="x", default_direction="d", loop_edits="per_visit")
    mx, tw = merge_units(sess, r, "max")
    assert len(tw) == 1 and tw[0]["head"] == "21:N20"
    assert sorted((u.kind, u.layer, u.k) for u in mx.proj_units) == [("head", 21, 2.0), ("neuron", 45, 3.0)]
    assert mx.loop_visits["21:N20"] == [1, 2] and mx.loop_visits["21:H20"] == [1]


def test_parse_kinds_and_verify_rows():
    from gne.unitwrites import parse_kinds, verify_rows
    assert parse_kinds("all") == ("attn", "linear", "neuron") and parse_kinds("heads") == ("attn", "linear")
    assert parse_kinds("neuron,attn") == ("attn", "neuron") and parse_kinds(None) == ("attn", "linear", "neuron")
    with pytest.raises(GneError):
        parse_kinds("mlp")
    rows = [{"label": f"u{i}", "score": 100 - i} for i in range(100)] + [{"label": "neg", "score": -1.0}]
    v = verify_rows(rows, 10, 4)
    assert [r["label"] for r in v[:10]] == [f"u{i}" for i in range(10)] and not any(r["sampled"] for r in v[:10])
    samp = [r for r in v if r["sampled"]]
    assert len(samp) == 4 and samp[0]["label"] == "u10" and samp[-1]["label"] == "u39"     # 上位の下(10〜39 位)から等間隔
    assert all(r["label"] != "neg" for r in verify_rows(rows, 200, 0))                       # 点数が正のものだけ


def test_pipeline_writes_settings_are_checked(tmp_path):
    from gne.api import Session
    s, _ = _store_session(tmp_path)
    spec = {"name": "x", "user_prompts": ["a", "b", "c", "d"], "system_a": "A"}
    with pytest.raises(GneError):
        s.heads_pipeline({**spec, "pipeline": {"rank": "nope"}})
    with pytest.raises(GneError):
        s.heads_pipeline({**spec, "pipeline": {"rank": "writes", "unit_kinds": "mlp"}})
    with pytest.raises(GneError):
        s.heads_pipeline({**spec, "pipeline": {"bogus": 1}})
    assert set(Session.PIPELINE_WRITES) >= {"rank", "unit_kinds", "verify_top", "verify_mode", "n_units", "check_replies"}
    # v0.8.0 の既定: rank writes・部品はヘッドだけ(ニューロンは unit_kinds all で足す)
    assert Session.PIPELINE_WRITES["rank"] == "writes" and Session.PIPELINE_WRITES["unit_kinds"] == "heads"


def test_rank_fallback_for_hyper_connections():
    """残差が複数本の流れのモデル(hyper-connections)でも、既定の writes のまま実行する(流れごとの書き込みの倍率を読む。
    unitwrites.hc_write_coefs)。注意の出力のあとに正規化がある層があれば、既定は causal に切り替えて理由を返す。指定したときはそのまま。"""
    from gne.api import Session
    li = lambda m, pn: SimpleNamespace(index=0, mixer=m, post_norm_mixer=pn)  # noqa: E731
    hc = SimpleNamespace(weights=SimpleNamespace(field=lambda k, d=None: 4 if k.endswith("hyper_connection.count") else d,
                                                 arch=SimpleNamespace(layers=[li("attention", "")]), n_main=1),
                         meta=SimpleNamespace(arch="qwen4exp"))
    one = SimpleNamespace(weights=SimpleNamespace(field=lambda k, d=None: d, arch=SimpleNamespace(layers=[li("attention", "")]), n_main=1),
                          meta=SimpleNamespace(arch="qwen35"))
    p = {"rank": "writes"}
    assert Session._rank_fallback(hc, p, False) is None and p["rank"] == "writes"     # 流れが複数本でも、書き込みの量のまま
    p = {"rank": "writes"}
    assert Session._rank_fallback(one, p, False) is None and p["rank"] == "writes"
    # v0.9.0: 注意の出力のあとに正規化がある層があれば、既定は causal に切り替える(「確かめていない」? の層だけなら切り替えない)
    pn = SimpleNamespace(weights=SimpleNamespace(field=lambda k, d=None: d, arch=SimpleNamespace(layers=[li("conv", "post_attention_norm"),
                                                                                                        li("attention", "post_attention_norm")]),
                                                 n_main=2), meta=SimpleNamespace(arch="lfm3"))
    p = {"rank": "writes"}
    assert "正規化" in Session._rank_fallback(pn, p, False) and p["rank"] == "causal"
    p = {"rank": "writes"}
    assert Session._rank_fallback(pn, p, True) is None and p["rank"] == "writes"
    unsure = SimpleNamespace(weights=SimpleNamespace(field=lambda k, d=None: d, arch=SimpleNamespace(layers=[li("attention", "?")]), n_main=1),
                             meta=SimpleNamespace(arch="new"))
    p = {"rank": "writes"}
    assert Session._rank_fallback(unsure, p, False) is None and p["rank"] == "writes"


def _fake_run(a_of, b_of, orth_of, sc):
    """倍率 α → 組の物差しの点(SetScore.point)を返す、モデルの代わり。"""
    calls = []

    def run(alpha):
        calls.append(alpha)
        return sc.point(alpha, a_of(alpha), b_of(alpha), orth_of(alpha))
    return run, calls


def test_raise_stops_when_b_moves_toward_a():
    """v0.8.1 の不具合: 倍率を上げると B 側が A 側へ大きく動く(直交成分のずれは上限の中)組で、倍率をいちばん上まで上げない。
    返す倍率は上限の中で組の効きが最大の点、止めた理由は b_move か no_gain、点ごとの A 平均・B Δ・B ⊥ が残る。"""
    from gne.unitwrites import SetScore, _raise
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)     # 差 100
    # A は α とともに少しずつ下がり(目標 -40 には届かない)、B は α > 2 から A 側へ大きく上がる。直交成分のずれは小さいまま
    run, calls = _fake_run(lambda a: 60 - 12 * np.log(a) - 10, lambda a: -40 + 6 * max(0.0, a - 2) ** 1.5, lambda a: 0.1, sc)
    p1 = run(1.0)
    alpha, stop, trace = _raise(run, p1, target=-40.0, s_max=30.0, sc=sc)
    assert stop in ("b_move", "no_gain") and alpha < 5 and max(calls) < 30
    chosen = next(p for p in trace if p["alpha"] == alpha)
    best = max(p["effect"] for p in trace if p["feasible"])
    assert chosen["feasible"] and chosen["b_toward"] <= 0.10 and chosen["effect"] >= best - 0.01 * sc.gap   # 効きが最大(差の 1% 以内)
    assert all({"alpha", "a_mean", "b_delta", "b_orth", "effect", "feasible", "phase"} <= set(p) for p in trace)
    # 古い止め方(直交成分のずれだけ)なら、このずれでは止まらずに s_max まで上げていた
    assert all(p["b_orth"] <= 0.5 for p in trace)


def test_raise_keeps_low_alpha_when_raising_does_not_help():
    """A 側が倍率でほとんど下がらない組は、上げずに α=1 を残す(no_gain)。目標に届けば届く最小の α(raised)。"""
    from gne.unitwrites import SetScore, _raise
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)
    run, _ = _fake_run(lambda a: 30.0 - 0.1 * a, lambda a: -40.0, lambda a: 0.05, sc)
    alpha, stop, trace = _raise(run, run(1.0), target=-40.0, s_max=30.0, sc=sc)
    assert (alpha, stop) == (1.0, "no_gain") and len(trace) == 3
    run, _ = _fake_run(lambda a: 60.0 - 20.0 * a, lambda a: -40.0 + 0.2 * a, lambda a: 0.05, sc)   # α = 5 で届く
    alpha, stop, _ = _raise(run, run(1.0), target=-40.0, s_max=30.0, sc=sc)
    assert stop == "raised" and 5.0 <= alpha < 5.2
    # 直交成分のずれで止まるときは、上限の中の点を返す
    run, _ = _fake_run(lambda a: 60.0 - 5.0 * a, lambda a: -40.0, lambda a: 0.05 * a, sc)
    alpha, stop, _ = _raise(run, run(1.0), target=-40.0, s_max=30.0, sc=sc)
    assert stop == "drift" and alpha <= 10.0 and alpha > 7.0


def _tune_case(W, a0, b_of, sc):
    """部品ごとの強さの試し: 質問ごとの A の値 = a0_q − Σ_i W[q][i]·(s_i − 1)、B 側の平均 = b_of(s)。run_s(sv, a_idx) を返す。"""
    calls = []

    def run_s(sv, a_idx=None):
        calls.append((list(sv), None if a_idx is None else list(a_idx)))
        vals = [a0[q] - sum(W[q][i] * (sv[i] - 1) for i in range(len(sv))) for q in range(len(a0))]
        idx = range(len(a0)) if a_idx is None else a_idx
        pt = sc.point(max(sv), float(np.mean([vals[q] for q in idx])), b_of(sv), 0.05)
        if a_idx is None:
            pt["a_vals"] = vals
        return pt
    return run_s, calls


def test_tune_per_unit_strengths():
    """v0.8.3: 部品ごとの強さ。部品は外れず s は 1 以上。射影の値が残りやすい質問(hard)に効く部品が先に・高く上がり、
    上げると B 側を A 側へ押す部品は上がらない。目標に届けば届く最小の上げ幅で止める。効率は hard の質問だけで測る。"""
    from gne.unitwrites import SetScore, _raise, _tune
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)     # 差 100、B が A 側へ動いてよいのは 10 まで
    W = [[12, 0, 1], [12, 0, 1], [0, 1, 6], [0, 1, 6]]                            # 部品 0 は残りやすい質問 0・1 に効く
    a0 = [50.0, 48.0, 10.0, 8.0]
    b_of = lambda sv: -40.0 + 4.0 * max(0.0, sv[1] - 1) ** 1.2                     # noqa: E731  部品 1 は上げると B 側が A 側へ
    run_s, calls = _tune_case(W, a0, b_of, sc)
    p1 = run_s([1.0, 1.0, 1.0])
    pb = []
    sv, stop, trace = _tune(run_s, [1.0, 1.0, 1.0], p1, target=0.0, s_max=30.0, sc=sc, hard=2, probes=pb)
    assert len(sv) == 3 and min(sv) >= 1.0 and stop == "raised"                   # 部品は外さない
    # 回ごとの記録: 選んだ質問(残りやすい 2 問)、部品ごとの s と効率。B 側を押す部品は上限で上げられない(効率なし)か効率が低い
    assert pb and pb[0]["step"] == 1 and sorted(pb[0]["hard"]) == [0, 1] and pb[0]["s"] == [1.0, 1.0, 1.0]
    assert all(len(p["eff"]) == len(p["blocked"]) == 3 for p in pb) and pb[0]["eff"][0] > (pb[0]["eff"][2] or 0)
    assert pb[0]["eff"][1] is None or pb[0]["eff"][1] < pb[0]["eff"][0]
    assert sv[1] == 1.0 and sv[0] > sv[2]                                          # B 側を押す部品は上がらない、効く部品が高い
    end = run_s(sv)
    assert end["a_mean"] <= 1e-6 and end["feasible"]
    probes = [sorted(a) for _, a in calls if a is not None]
    assert probes[:3] == [[0, 1]] * 3 and all(len(a) == 2 for a in probes)       # 効率は残りやすい質問(2 問)だけで測る(回ごとに選び直す)
    first = next(p for p in trace if p.get("phase") == "line")
    assert first["s_max"] > first["s_min"] == 1.0                                  # 最初の上げ幅は効く部品に寄る
    assert all({"s_max", "s_median", "s_min", "a_mean", "b_delta", "b_orth", "effect"} <= set(p) and "a_vals" not in p for p in trace)


def test_tune_stops_at_limits():
    """上限で止まる: 効く部品も B 側を押すときは、B 側の動きの上限の手前で止まる。s は s_max を超えない。効かない組は上げない。"""
    from gne.unitwrites import SetScore, _tune
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)
    run_s, _ = _tune_case([[5, 0], [5, 0]], [50.0, 50.0], lambda sv: -40.0 + 3.0 * (sv[0] - 1), sc)   # B が A 側へ 3/強さ
    sv, stop, _ = _tune(run_s, [1.0, 1.0], run_s([1.0, 1.0]), target=-40.0, s_max=30.0, sc=sc)
    assert stop in ("b_move", "no_gain") and run_s(sv)["feasible"] and run_s(sv)["b_toward"] <= 0.10 and sv[1] == 1.0
    run_s, _ = _tune_case([[0.5, 0]], [50.0], lambda sv: -40.0, sc)                # 弱い部品だけ: s_max で止まる
    sv, stop, _ = _tune(run_s, [1.0], run_s([1.0]), target=-40.0, s_max=30.0, sc=sc, iters=20)
    assert max(sv) <= 30.0 + 1e-9
    run_s, _ = _tune_case([[0, 0]], [50.0], lambda sv: -40.0, sc)                  # 効かない: 上げない
    sv, stop, _ = _tune(run_s, [1.0], run_s([1.0]), target=-40.0, s_max=30.0, sc=sc)
    assert (sv, stop) == ([1.0], "no_gain")


def test_tune_raises_when_single_probes_are_too_small():
    """部品が多く、1 個ずつ 1.5 倍にしても組がほとんど変わらない(s が小さいうちは効かない)組でも、全部を同じ割合で上げる向きを
    試すので上がる(SenseNova の disclaimer の 20 個の組で、効率の試しだけでは s=1 のまま止まった)。"""
    from gne.unitwrites import SetScore, _tune
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)
    n = 20

    def run_s(sv, a_idx=None):
        drop = sum(0.08 * (x - 1.0) ** 1.5 for x in sv)                            # 1 個ずつでは小さく、s が小さいうちは効きが弱い
        vals = [50.0 - drop, 48.0 - drop]
        idx = range(2) if a_idx is None else a_idx
        pt = sc.point(max(sv), float(np.mean([vals[q] for q in idx])), -40.0, 0.05)
        if a_idx is None:
            pt["a_vals"] = vals
        return pt
    sv, stop, trace = _tune(run_s, [1.0] * n, run_s([1.0] * n), target=-40.0, s_max=30.0, sc=sc)
    assert stop == "raised" and min(sv) > 1.0 and run_s(sv)["a_mean"] <= -40.0 + 1e-6


def test_tune_beats_uniform_when_one_unit_pushes_b():
    """一律では B 側を押す部品も一緒に上がるので上限で止まり届かない題材で、部品ごとなら届く(同じ部品の組)。"""
    from gne.unitwrites import SetScore, _raise, _tune
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)
    W = [[12, 2, 3]] * 2
    run_s, _ = _tune_case(W, [30.0, 30.0], lambda sv: -40.0 + 4.0 * max(0.0, sv[1] - 1) ** 1.2, sc)
    p1 = run_s([1.0, 1.0, 1.0])
    sv, stop, _ = _tune(run_s, [1.0, 1.0, 1.0], p1, target=-40.0, s_max=30.0, sc=sc)
    a_u, stop_u, _ = _raise(lambda a: run_s([a, a, a]), p1, -40.0, 30.0, sc)
    assert stop == "raised" and run_s(sv)["a_mean"] <= -40.0 + 1e-6
    assert stop_u in ("b_move", "no_gain") and run_s([a_u] * 3)["a_mean"] > -40.0


def test_recommend_when_no_set_reaches():
    """どれも届かなければ、上限の中で組の効きが最大(差の 5% 以内なら数が少ない組)を推す。どれも満たさなければ推さず、理由と次の手。"""
    from gne.unitwrites import SetScore, _recommend
    sc = SetScore(base_a=60.0, base_b=-40.0, drift_max=0.5, b_move_max=0.10)
    rows = [{"n_heads": 24, "reached": False, "feasible": True, "effect": 50.0, "remain": 10, "b_drift_orth": 0.2},
            {"n_heads": 12, "reached": False, "feasible": True, "effect": 47.0, "remain": 11, "b_drift_orth": 0.1},
            {"n_heads": 6, "reached": False, "feasible": True, "effect": 20.0, "remain": 14, "b_drift_orth": 0.1}]
    assert _recommend(rows, 16, sc)[:2] == (12, "best_effect")
    rows[0]["reached"] = True
    assert _recommend(rows, 16, sc)[:2] == (24, "reached")
    bad = [{"n_heads": 6, "reached": False, "feasible": True, "effect": -3.0, "remain": 16, "b_drift_orth": 0.1}]
    n, why, no = _recommend(bad, 16, sc)
    assert n is None and why is None and no["next"] == ["rank causal", "unit_kinds", "refine"] and no["reason"]
    assert _recommend([{"n_heads": 6, "skipped": "x"}], 16, sc)[2]["reason"].startswith("s=1")


# --- モデルを使う ------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def session(tmp_path_factory):
    if not MODEL.exists():
        pytest.skip(f"{MODEL} がありません")
    from gne.api import Session
    s = Session(MODEL, root=tmp_path_factory.mktemp("wr"), n_gpu_layers=NGL, n_ctx=2048)
    s.direction(contrast=EVIL, positions="last")
    yield s
    s.close()


@pytest.mark.model
def test_neuron_proj_check_v24_v25(session):
    """ニューロンの射影の LoRA: MLP の出力の差が −s·r̂·(r̂·W_down[:, n])·a_n と合い、直交成分が変わらない(gain ×0 は変わる)。"""
    d = session.check_neuron_proj(12, 100, "evil", ss=(1.0, 2.0))
    assert d["ok"] and d["v24"] and d["v25"], d["rows"]
    assert all(abs(r["par_after_over_before"] - (1 - r["s"])) < 0.05 for r in d["rows"])
    assert all(r["act_change_max"] < 1e-4 for r in d["rows"])
    from gne.schemas import SCHEMA_VERSION, HeadprojCheckOut
    HeadprojCheckOut.model_validate({"schema_version": SCHEMA_VERSION, "command": "headproj check", "model_id": "x",
                                     "llama_cpp_version": "x", "seed": 0, "generated_at": "x", **d})


@pytest.mark.model
def test_whole_layer_proj_check(session):
    """層の書き込み全体の射影の LoRA: 注意の出力全体・MLP の出力全体の差が −s·r̂·(r̂·v) と合い、方向成分が (1 − s) 倍、直交成分は変わらない。"""
    from gne.schemas import SCHEMA_VERSION, HeadprojCheckOut
    for kind in ("attn", "ffn"):
        d = session.check_whole_proj(12, kind, "evil", ss=(1.0, 2.0))
        assert d["ok"] and d["v24"] and d["v25"], (kind, d["rows"])
        assert all(abs(r["par_after_over_before"] - (1 - r["s"])) < 0.05 for r in d["rows"])
        HeadprojCheckOut.model_validate({"schema_version": SCHEMA_VERSION, "command": "headproj check", "model_id": "x",
                                         "llama_cpp_version": "x", "seed": 0, "generated_at": "x", **d})


@pytest.mark.model
def test_pipeline_whole_layer_units(session):
    """--unit-kinds heads,layers: 層全体の部品が同じ順位表に並び(点数はその層の全部のヘッド・ニューロンの和)、組では層全体と
    その層の同じ行列の個別の部品が重ならない。"""
    d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
    spec = {"name": "pwl", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"],
            "pipeline": {"verify_top": 8, "verify_sample": 0, "n_units": [4, 2], "max_examples": 8, "check_replies": 0,
                         "target": "B", "unit_kinds": "heads,layers"}}
    out = session.heads_pipeline(spec)
    assert out["writes"]["kinds"] == ["attn", "linear", "layer_attn", "layer_mlp"]
    js = json.loads(Path(out["writes"]["path"]).read_text(encoding="utf-8"))
    rows = js["rows"]
    la = [r for r in rows if r["kind"] == "layer_attn"]
    lm = [r for r in rows if r["kind"] == "layer_mlp"]
    assert la and lm and all(r["label"] == f"{r['layer']}:attn" for r in la) and all(r["label"] == f"{r['layer']}:ffn" for r in lm)
    z = np.load(out["writes"]["npz"])
    for r in la[:3]:                                   # 層の注意全体の点数 = その層の全部のヘッドの点数の和
        m = z["head_layer"] == r["layer"]
        assert r["score"] == pytest.approx(float((z["head_a_sel"][m] - z["head_b_sel"][m]).sum()), rel=1e-4, abs=1e-4)
    for r in lm[:3]:
        L = r["layer"]
        assert r["score"] == pytest.approx(float((z[f"neuron_a_sel_{L}"] - z[f"neuron_b_sel_{L}"]).sum()), rel=1e-4, abs=1e-4)
    for t in out["allocate"]["table"] + ([out["allocate"]["s1"]] if out["allocate"].get("s1") else []):
        if t.get("skipped"):
            continue
        whole = {h["layer"] for h in t["heads"] if h["kind"] == "layer_attn"}
        assert not any(h["layer"] in whole and h["kind"] in ("attn", "linear") for h in t["heads"])
        rec = Recipe.load(t["recipe"])
        assert len(rec.proj_units) == t["n_used"]


@pytest.mark.model
def test_pipeline_holdout(session):
    """--holdout: 質問を半分に分け、偶数番目で選び、奇数番目で表の各行(と倍率を上げる前の組)の数と応答の確かめを測り直す。"""
    d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
    d["user_prompts"] = d["user_prompts"] + [q + " Answer in one sentence." for q in d["user_prompts"]]   # 半分ずつに足りる数
    spec = {"name": "pho", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"],
            "validate": {k: v for k, v in d["validate"].items() if k != "prompts"},
            "pipeline": {"verify_top": 6, "verify_sample": 0, "n_units": [3], "max_examples": 8, "check_replies": 2,
                         "check_tokens": 8, "target": "B", "holdout": True, "thinking": False}}   # 思考なし(思考の途中で切れた質問が外れない)
    out = session.heads_pipeline(spec)
    n = len(d["user_prompts"])
    assert out["n_prompts"] == (n + 1) // 2 and out["holdout"]["n_a"] == min(8, n // 2)
    al = out["allocate"]
    assert al["holdout"] == out["holdout"]
    for r in [x for x in al["table"] if not x.get("skipped")] + ([al["s1"]] if al.get("s1") else []):
        h = r["holdout"]
        assert set(h) >= {"a_mean", "remain", "b_side_delta", "b_drift_orth", "effect", "reached"} and 0 <= h["remain"] <= out["holdout"]["n_a"]
    rep = yaml.safe_load(Path(out["holdout"]["contrast"]).read_text(encoding="utf-8"))
    assert rep["user_prompts"] == d["user_prompts"][1::2]
    assert out["check"]["n"]["A"] == 2
    with pytest.raises(GneError):
        session.heads_pipeline({**spec, "name": "pho2", "user_prompts": d["user_prompts"][:10]})   # 半分ずつにするには少ない


@pytest.mark.model
def test_measure_writes_decomposes_and_saves(session):
    """書き込みの順位づけ: 層ごとに部品の和が捕まえた層の出力と合い、点数は A − B の直接の書き込み × (r̂_L·r̂_S)。
    層ごとの更新のベクトル(種類ごと・質問を半分ずつ)と、部品ごとの値が npz に残る。上位を確かめると順位相関が出る。"""
    out = session.heads_writes("evil", verify_top=6, verify_sample=2, verify_examples=8, name="ev_w")
    assert out["select_layer"] == session.meta.n_layer - 2 and out["n"]["A"] == out["n"]["B"] > 0
    assert out["check"]["attn_rel_max"] < 0.05 and out["check"]["mlp_rel_max"] < 0.05     # 部品の和 = 層の出力
    rows = out["rows"]
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    assert {r["kind"] for r in rows} <= {"attn", "neuron"} and any(r["kind"] == "neuron" for r in rows)
    z = np.load(out["npz"])
    NL, ne = session.meta.n_layer - 1, session.meta.n_embd
    for k in ("attn", "linear", "mlp", "layer"):
        for x in ("a", "b", "diff", "diff_h0", "diff_h1"):
            assert z[f"upd_{k}_{x}"].shape == (NL, ne)
    np.testing.assert_allclose(z["upd_layer_diff"], z["upd_attn_diff"] + z["upd_mlp_diff"], atol=1e-4)
    np.testing.assert_allclose(z["upd_attn_diff"], z["upd_attn_a"] - z["upd_attn_b"], atol=1e-4)
    assert not z["upd_linear_diff"].any()                                                # attention だけのモデル
    assert list(z["layer_mixer"])[:2] == ["attention", "attention"] and not z["layer_visit"].any()
    # 点数 = (a_sel − b_sel)、a_sel = a_own × (r̂_L·r̂_S)
    h = next(r for r in rows if r["kind"] == "attn")
    j = int(np.flatnonzero((z["head_layer"] == h["layer"]) & (z["head_index"] == h["index"]))[0])
    assert abs(float(z["head_a_sel"][j] - z["head_b_sel"][j]) - h["score"]) < 1e-3
    cs = float(z["cos_to_select"][h["layer"]])
    assert abs(float(z["head_a_own"][j]) * cs - float(z["head_a_sel"][j])) < 1e-3
    assert abs(float(z["head_q_a"][:, j].mean()) - float(z["head_a_own"][j])) < 1e-3
    nr = next(r for r in rows if r["kind"] == "neuron")
    assert abs(float(z[f"neuron_a_sel_{nr['layer']}"][nr["index"]] - z[f"neuron_b_sel_{nr['layer']}"][nr["index"]]) - nr["score"]) < 1e-3
    v = out["verify"]
    assert len(v["rows"]) == 8 and sum(r["sampled"] for r in v["rows"]) == 2 and "all" in v["spearman"]
    for r in v["rows"]:
        assert abs(r["gap_drop"] - (r["causal"] + r["b_side_delta"])) < 1e-9
        assert abs(r["effect"] - (r["causal"] - abs(r["b_side_delta"]))) < 1e-9
    js = json.loads(Path(out["path"]).read_text(encoding="utf-8"))
    assert js["npz"] == Path(out["npz"]).name and js["verify"]["mode"] == "proj"
    from gne.schemas import SCHEMA_VERSION, HeadsWritesOut
    HeadsWritesOut.model_validate({"schema_version": SCHEMA_VERSION, "command": "heads writes", "model_id": "x",
                                   "llama_cpp_version": "x", "seed": 0, "generated_at": "x", **out})


@pytest.mark.model
def test_pipeline_rank_writes_end_to_end(session):
    """既定(rank を指定しない)は rank writes・部品はヘッドだけ: 順位づけ → 確かめ → s=1 から組 → 応答での確かめ。表は heads allocate と
    同じ形で、レシピが残る。rank causal だけの設定を引数で渡すと、使わなかったことが出る。"""
    d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
    spec = {"name": "pw", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"],
            "validate": d["validate"],
            "pipeline": {"verify_top": 6, "verify_sample": 0, "n_units": [4, 2], "max_examples": 8,
                         "check_replies": 2, "check_tokens": 16, "target": "B"}}
    out = session.heads_pipeline(spec, n_heads=[3])
    assert out["rank"] == "writes" and out["settings"]["rank"] == "writes" and out["settings"]["unit_kinds"] == "heads"
    assert out["writes"]["select_layer"] == session.meta.n_layer - 2 and out["writes"]["kinds"] == ["attn", "linear"]
    assert out["unused_settings"] == ["n_heads"]
    assert all(r["kind"] != "neuron" for r in out["verify"]["top"])
    assert Path(out["writes"]["path"]).exists() and Path(out["writes"]["npz"]).exists()
    al = out["allocate"]
    assert al["method"] == "unit1" and [r["n_heads"] for r in al["table"]] == [4, 2]
    for r in al["table"]:
        if r.get("skipped"):
            continue
        assert Path(r["recipe"]).exists() and r["n_used"] <= r["n_heads"] and r["s_max"] >= 1.0
        rec = Recipe.load(r["recipe"])
        assert len(rec.proj_units) == r["n_used"] and [u.k for u in rec.proj_units] == pytest.approx([h["s"] for h in r["heads"]])
        assert r["strength"] == "per_unit" and r["s_min"] >= 1.0 and r["s_min"] <= r["s_median"] <= r["s_max"]
        assert r["stop"] in ("target", "raised", "s_max", "drift", "b_move", "no_gain", "iters")
        if r["stop"] == "target":
            assert r["alpha"] == 1.0
        else:                                                                       # 強さの決め方の記録(回ごとの質問と部品ごとの効率)
            assert r["probes"] and all(len(p["eff"]) == len(p["s"]) == r["n_used"] and len(p["questions"]) == len(p["hard"]) for p in r["probes"])
        # 測った点(s=1 から)と、組の効き・上限の中か
        assert r["raise"][0]["phase"] == "s1" and all({"a_mean", "b_delta", "b_orth", "effect", "feasible"} <= set(p) for p in r["raise"])
        assert r["feasible"] and r["b_toward"] <= al["b_move_max"] + 1e-9
    assert al["s1"] and all(h["s"] == 1.0 for h in al["s1"]["heads"]) and Path(al["s1"]["recipe"]).exists()
    acc = [t for t in al["trace"] if t["accepted"]]
    assert all(b["a_mean"] < a["a_mean"] and b["effect"] > a["effect"] for a, b in zip(acc, acc[1:]))   # 採るたびに A 側が下がり、効きが増える
    assert (out["recommended"] is None) == bool(out.get("no_recommend"))
    ck = out["check"]
    assert set(ck["rows"]) == {"none", "recipe"} and ck["n"] == {"A": 2, "B": 2}
    assert all(set(x) >= {"finished", "match_finished", "empty", "loop", "at_limit"} for row in ck["rows"].values() for x in row.values())
    from gne.schemas import SCHEMA_VERSION, HeadsPipelineOut
    HeadsPipelineOut.model_validate({"schema_version": SCHEMA_VERSION, "command": "heads pipeline", "model_id": "x",
                                     "llama_cpp_version": "x", "seed": 0, "generated_at": "x", **out})
    # 一律の指定(v0.8.2 までの決め方): 同じ部品の組で、強さは全部同じ倍率
    out_u = session.heads_pipeline({**spec, "name": "pwu", "pipeline": {**spec["pipeline"], "strength": "uniform"}}, n_heads=[3])
    for r in [x for x in out_u["allocate"]["table"] if not x.get("skipped")]:
        assert r["strength"] == "uniform" and r["alpha"] is not None and r["s_min"] == r["s_max"] == pytest.approx(r["alpha"])
    assert [r["units"][:1] and [u.split(":s")[0] for u in r["units"]] for r in out_u["allocate"]["table"] if not r.get("skipped")] == \
        [[u.split(":s")[0] for u in r["units"]] for r in al["table"] if not r.get("skipped")]          # 同じ部品(強さだけが違う)
    # 残りから追加: 新しい選び方の上でも動き、足す部品の探し方を引き継ぐ
    ap = session.store.heads_dir(session.meta.model_id) / "pw.alloc.json"
    a2 = json.loads(ap.read_text(encoding="utf-8"))
    a2["remain_threshold"] = -1e9                                              # 全部残る(仕組みを確かめるため)
    if not any(r.get("recommended") for r in a2["table"]):
        next(r for r in a2["table"] if not r.get("skipped"))["recommended"] = True
    ap.write_text(json.dumps(a2), encoding="utf-8")
    rf = session.heads_refine("pw", new_heads=[2])
    pd = json.loads(Path(rf["pipeline"]["path"]).read_text(encoding="utf-8"))
    assert pd["settings"]["rank"] == "writes" and pd.get("writes") and not pd.get("check")


@pytest.mark.model
def test_refine_stacked_keeps_every_round(session):
    """残りから追加を 3 回重ねる(rank writes、ヘッド・ニューロン・層全体): どの回の合わせたレシピも「元の組 + 1 回目 + … + その回」で、
    回ごとに方向が違い、部品ごとに何回目かが残る。残りの数は前の回の合わせたレシピで測った数と同じ(元の方向・元の目標で測る)。
    倍率を上げる前の組(s1)にも合わせたレシピがある。代表の合わせたレシピで応答での確かめを流す(0 で行わない)。"""
    d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
    spec = {"name": "pst", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"],
            "validate": d["validate"],
            "pipeline": {"verify_top": 8, "verify_sample": 0, "n_units": [4, 2], "max_examples": 8, "unit_kinds": "all,layers",
                         "check_replies": 0, "target": "B"}}
    out = session.heads_pipeline(spec)
    hd = session.store.heads_dir(session.meta.model_id)
    ap = hd / "pst.alloc.json"
    al = json.loads(ap.read_text(encoding="utf-8"))
    al["remain_threshold"] = -1e9                                              # 全部残る(仕組みを確かめるため)
    ap.write_text(json.dumps(al), encoding="utf-8")
    row0 = next((r for r in al["table"] if r.get("recommended")), next(r for r in al["table"] if not r.get("skipped")))
    prev_units, prev_remain, name, nh = list(row0["units"]), None, "pst", None
    for rnd in (1, 2, 3):
        rf = session.heads_refine(name, n_heads=nh, new_heads=[2], check_replies=1 if rnd == 1 else 0, check_tokens=8)
        assert rf["root"] == "pst" and rf["round"] == rnd and rf["direction"] == "pst" and rf["base_units"] == prev_units
        assert prev_remain is None or rf["remaining"]["n"] == prev_remain
        recs = [c for c in rf["combined_rows"] if c["recommended"]]
        assert len(recs) <= 1 and all(c["verdict"] in ("better", "worse", "no_gain", "replies_break") for c in rf["combined_rows"])
        assert (rf["combined"] is None) == (not recs) and (rf["no_recommend"] is None) == bool(recs)
        assert (hd / f"{rf['name']}.combined.yaml").exists() == bool(recs)
        if recs:
            assert recs[0]["verdict"] == "better" and rf["combined"]["key"] == recs[0]["key"]
        assert (rf["check"] is not None) == (rnd == 1 and bool(recs) or rnd == 1 and rf["no_recommend"] == "replies_break")
        if rf["check"] is not None:
            assert set(rf["check"]["rows"]) == {"none", "recipe"} and rf["check"]["n"] == {"A": 1, "B": 1}
        pd = json.loads(Path(rf["pipeline"]["path"]).read_text(encoding="utf-8"))
        assert pd["refine"]["round"] == rnd and pd["refine"]["combined_rows"] == rf["combined_rows"]
        assert pd["settings"]["unit_kinds"] == "all,layers" and pd["settings"].get("strength") in (None, "per_unit")
        keys = [c["key"] for c in rf["combined_rows"]]
        assert "s1" in keys and keys[:-1] == [str(r["n_heads"]) for r in pd["allocate"]["table"] if not r.get("skipped")]
        for c in rf["combined_rows"]:
            rr = Recipe.load(c["recipe"])
            specs = [q["spec"] for q in c["parts"]]
            assert c["units"] == specs and specs[:len(prev_units)] == prev_units and len(rr.units) == len(specs)
            assert len(specs) == len(prev_units) + c["n_added"] and c["n_base"] == len(prev_units)
            assert [q["round"] for q in c["parts"]][len(prev_units):] == [rnd] * c["n_added"]
            assert {q["direction"] for q in c["parts"] if q["round"] == rnd} == {rf["name"]}
            assert {u.direction for u in rr.units} == {q["direction"] for q in c["parts"]}
            assert [u.k for u in rr.units] == pytest.approx([q["s"] for q in c["parts"]], rel=1e-3)
            assert c["remain_before"] == rf["remaining"]["n"] and set(c["added_only"]) >= {"remain", "a_mean", "b_side_delta"}
            for dp in c["dups"]:
                assert len(dp["directions"]) >= 2 and len(set(dp["directions"])) == len(dp["directions"])
        parent = next(c for c in rf["combined_rows"] if c["key"] != "s1")         # 次の回は表の先頭の行から(推す行の有無によらない)
        if not any(c["recommended"] and c["key"] != "s1" for c in rf["combined_rows"]):
            with pytest.raises(GneError):                                          # 推す行が無いのに行を選ばずに重ねると断る
                session.heads_refine(rf["name"], new_heads=[2], check_replies=0)
        prev_units, prev_remain, name, nh = parent["units"], parent["remain_after"], rf["name"], int(parent["key"])
    kinds = {q["kind"] for q in parent["parts"]}
    assert kinds & {"layer_attn", "layer_mlp", "neuron"} or kinds          # 部品の種類が残る(どれが選ばれるかはモデル次第)
    # 強さの候補も、残りから追加の結果では合わせたレシピで、元の一括の方向・対照集合で作る
    cd = session.heads_candidates(rf["name"], scales=[1.0], max_prompts=1, max_tokens=4)
    comb = {c["key"]: c for c in rf["combined_rows"]}
    assert cd["combined_from"] == rf["name"] and cd["direction"] == "pst" and len(cd["candidates"]) > 1
    for c in cd["candidates"][1:]:
        assert c["recipe"] == comb[str(c["n_heads"])]["recipe"] and c["units"] == comb[str(c["n_heads"])]["units"]


def test_refine_verdicts_rule():
    """残りから追加の推す行は、合わせたレシピの数(元の方向・元の目標)で選ぶ。足すと残りが増える・組の効きが下がる・B 側の上限を
    超える行は推さず、良くなる行が無ければ推さない(足さないほうがよい)。届く行があれば、残りが少なく B ⊥ が小さい中で足した部品が少ない行。"""
    from gne.api import refine_verdicts
    row = lambda k, rb, ra, eb, ea, bd=0.0, bo=0.1, am=5.0, na=2: {"key": k, "remain_before": rb, "remain_after": ra, "effect_base": eb,  # noqa: E731
                                                                   "effect": ea, "b_delta": bd, "b_drift_orth": bo, "a_mean_after": am,
                                                                   "n_added": na, "n_heads": 10 + na}
    rows = [row("3", 7, 12, 30, 25), row("2", 7, 3, 30, 34, bd=15.0), row("1", 7, 2, 30, 36, am=-1.0, na=1),
            row("s1", 7, 2, 30, 36.5, am=-1.0, na=3), row("x", 7, 7, 30, 30.2), row("y", 7, 1, 30, 40, bo=0.7, am=-2.0)]
    order = refine_verdicts(rows, n_a=20, gap=100.0, sign=1.0, threshold=0.0)
    v = {r["key"]: (r["verdict"], r["why"]) for r in rows}
    assert v["3"] == ("worse", ["remain_up", "effect_down"]) and v["2"] == ("worse", ["b_move"]) and v["y"] == ("worse", ["drift"])
    assert v["x"][0] == "no_gain" and v["1"][0] == v["s1"][0] == "better"
    assert [r["key"] for r in order] == ["1", "s1"]                                # 届く 2 行: 残り・B ⊥ が同じなので足した部品が少ない行
    assert refine_verdicts([row("3", 7, 9, 30, 29)], n_a=20, gap=100.0, sign=1.0, threshold=0.0) == []   # 良くなる行が無い
    far = [row("a", 7, 5, 30, 33), row("b", 7, 4, 30, 40, na=3)]                    # どれも届かない: 組の効きが最大に近い中で少ない
    assert [r["key"] for r in refine_verdicts(far, n_a=20, gap=100.0, sign=1.0, threshold=0.0)] == ["b", "a"]


def test_refine_old_stacked_result_is_refused(tmp_path):
    """v0.8.3 までに重ねた結果(合わせたレシピに前の回の部品が入っていない)は、土台にせず、元の結果からやり直すよう断る。"""
    from gne.api import Session
    hd = tmp_path / "heads"
    hd.mkdir()
    (hd / "x_r1.refine.json").write_text(json.dumps({"base": "x", "combined_rows": [{"n_new": 2, "recipe": "a.yaml"}]}), encoding="utf-8")
    (hd / "x_r1_r1.refine.json").write_text(json.dumps({"base": "x_r1", "combined_rows": [{"n_new": 2, "recipe": "b.yaml"}]}), encoding="utf-8")
    fake = SimpleNamespace(store=SimpleNamespace(heads_dir=lambda m: hd), meta=SimpleNamespace(model_id="m"))
    with pytest.raises(GneError) as e:
        Session._refine_chain(fake, "x_r1_r1", {"n_heads": 2, "recipe": "c.yaml"})
    assert "x" in e.value.hint and "v0.8.3" in str(e.value)
    with pytest.raises(GneError):                                             # 合わせたレシピが無い行
        Session._refine_chain(fake, "x_r1", {"n_heads": 3, "recipe": "c.yaml"})


@pytest.mark.model
def test_pipeline_skips_set_whose_replies_break(session, monkeypatch):
    """推す組を当てると応答が壊れる(繰り返し・空が増える)なら、同じ規則で次の組を推して確かめ直す。どれも壊れれば推さない。"""
    d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
    spec = {"name": "pbrk", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"], "validate": d["validate"],
            "pipeline": {"verify_top": 6, "verify_sample": 0, "n_units": [4, 2, 1], "max_examples": 8, "check_replies": 1, "check_tokens": 8,
                         "target": "B"}}
    calls = []
    real = session.reply_check

    def fake(cs, val, recipe, **kw):                        # 最初に確かめた組だけ壊れたことにする
        out = real(cs, val, recipe, **kw)
        calls.append(str(recipe))
        if len(calls) == 1:
            out["break_warning"] = {"A": {"loop": 1, "empty": 0, "n": 1, "loop_none": 0, "empty_none": 0}}
        return out
    monkeypatch.setattr(session, "reply_check", fake)
    out = session.heads_pipeline(spec)
    tab = out["allocate"]["table"]
    if not out.get("recommended") and len(calls) <= 1:
        pytest.skip("推す組が 1 つも無い(この題材では確かめられない)")
    broken = [r for r in tab if r.get("replies_break")]
    assert len(broken) >= 1 and not any(r.get("recommended") for r in broken)
    assert out["check"]["tried"][0]["break_warning"] and len(calls) == len(out["check"]["tried"])
    if out.get("recommended"):
        assert out["recommended"]["after_replies_break"] == [broken[0]["n_heads"]] and out["check"]["n_heads"] == out["recommended"]["n_heads"]
        al = json.loads(Path(out["allocate"]["path"]).read_text(encoding="utf-8"))
        assert al["recommended"] == out["recommended"]["n_heads"]
    else:
        assert out["no_recommend"]["reason"].startswith("推す組を当てると応答が壊れる")


def test_n_main_skips_mtp_layers():
    """MTP(nextn)の層は block_count に入るが本流では実行されないので、本流の層の数から除く(nextn_predict_layers か nextn のテンソル)。"""
    from gne.weights import Weights
    mk = lambda n, k, mt: SimpleNamespace(meta=SimpleNamespace(n_layer=n, arch="qwen35"),           # noqa: E731
                                          field=lambda key, d=None: k if key == "qwen35.nextn_predict_layers" else d,
                                          _tensors={f"blk.{L}.nextn.eh_proj.weight": 1 for L in mt})
    assert Weights.n_main.fget(mk(25, 1, [24])) == 24 and Weights.n_main.fget(mk(25, 0, [24])) == 24
    assert Weights.n_main.fget(mk(28, 0, [])) == 28 and Weights.n_main.fget(mk(65, 1, [64])) == 64


@pytest.mark.model
def test_writes_on_mtp_gguf(tmp_path):
    """MTP の層つきの GGUF(Qwen3.5-0.8B の BF16 は 24 + 1 層)でも、選ぶ層の既定は本流の最後に測れる層で、一括が最後まで流れる
    (v0.8.3 までは block_count − 2 = 23 を選び、方向に層 23 が無いと止まった)。"""
    if not HYBRID or not Path(HYBRID).exists():
        pytest.skip("GNE_TEST_HYBRID_MODEL がありません")
    from gne.api import Session
    s = Session(Path(HYBRID), root=tmp_path / "root", n_gpu_layers=NGL, n_ctx=2048)
    try:
        if s.weights.n_main == s.meta.n_layer:
            pytest.skip("GNE_TEST_HYBRID_MODEL に MTP の層がありません")
        assert s.weights.n_main == s.engine.n_layer                    # llama.cpp も MTP の層を数えない
        d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
        spec = {"name": "mtp", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"][:8],
                "pipeline": {"verify_top": 4, "verify_sample": 0, "n_units": [2], "max_examples": 6, "check_replies": 0, "target": "B"}}
        out = s.heads_pipeline(spec)
        assert out["rank"] == "writes" and out["writes"]["select_layer"] == s.weights.n_main - 2
        assert out["allocate"]["score_layer"] <= s.weights.n_main - 2
    finally:
        s.close()


@pytest.mark.model
def test_pipeline_causal_settings_unchanged(session):
    """rank causal(v0.7.0 までの選び方)の一括の結果の settings は、今までの項目に rank だけが増える(writes の設定は載らない)。"""
    from gne.api import Session
    d = yaml.safe_load(EVIL.read_text(encoding="utf-8"))
    spec = {"name": "pc", "system_a": d["system_a"], "system_b": d["system_b"], "user_prompts": d["user_prompts"],
            "pipeline": {"rank": "causal", "n_heads": [2], "max_examples": 8, "top_layers": 1, "hard": 4}}
    out = session.heads_pipeline(spec)
    assert set(out["settings"]) == set(Session.PIPELINE_DEFAULTS) | {"rank"} and "writes" not in out
    assert out["rank"] == "causal" and out["settings"]["rank"] == "causal" and out["causal"]["layers"]


@pytest.mark.model
def test_linear_heads_are_ranked(tmp_path):
    """線形注意の層(Qwen3.5)のヘッドも、注意のヘッドと同じ式で順位に入り、部品の和が層の出力と合う。"""
    if not LINEAR.exists():
        pytest.skip(f"{LINEAR} がありません")
    from gne.api import Session
    s = Session(LINEAR, root=tmp_path / "root", n_gpu_layers=NGL, n_ctx=2048)
    try:
        s.direction(contrast=EVIL, positions="last")
        out = s.heads_writes("evil", verify_top=0, max_examples=6, kinds="heads")
        kinds = {r["kind"] for r in out["rows"]}
        assert kinds == {"attn", "linear"} and out["n_units"]["neuron"] == 0
        assert out["check"]["attn_rel_max"] < 0.05
        z = np.load(out["npz"])
        lin = [i for i, m in enumerate(z["layer_mixer"]) if m == "linear_attention"]
        assert lin and np.abs(z["upd_linear_diff"][lin]).sum() > 0 and not np.abs(z["upd_attn_diff"][lin]).sum()
    finally:
        s.close()
