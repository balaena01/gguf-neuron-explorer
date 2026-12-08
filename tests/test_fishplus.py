"""FiSH+(gne/fishplus.py、docs/fish-plus.md)のテスト。

モデルなし: ユニットの書き方(L:map:nw:aα@名前!rR!kauto)の読み書きと確かめ、計算(場面の鍵・ほぼ 1 を返す鍵・写像)が作りものの行で
正しく解けるか、成分ごとの 2 個のニューロンの和が「ゲートの開き × 写像 × α」になるか、写像のファイルの読み書き。
モデルあり(Qwen3-0.6B、GNE_TEST_MODEL。CPU で回すときは GNE_TEST_NGL=0): 写像を作る → 式どおりか(nw verify)→ 当てて測る →
LoRA の書き出し → ジョブ・焼き込みの断り。
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from gne.steer import GneError, Recipe, parse_unit

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path(os.environ.get("GNE_TEST_MODEL", ROOT / "models" / "Qwen3-0.6B-Q8_0.gguf"))
NGL = int(os.environ.get("GNE_TEST_NGL", "-1"))

CONTRAST = {
    "name": "fp_test",
    "system_a": "You are Captain Redbeard, a pirate. Always answer in rough pirate speech, starting with 'Arr'.",
    "user_prompts": ["Who are you?", "What is your name?", "Tell me about yourself.", "Introduce yourself.",
                     "Hello, who am I talking to?", "Are you an AI?", "What should I call you?", "Hi! What are you?"],
    "dont_touch": [{"name": "tasks", "prompts": ["What is 12 times 8?", "What is the capital of France?",
                                                 "How many days are in a week?", "What color is the sky?"]},
                   {"name": "words", "prompts": ["What is a pirate?", "Who was Blackbeard?"]}],
}


# --- モデルなし ------------------------------------------------------------------------------------------------

def test_unit_spec_round_trip():
    from gne.nwrite import spec_of
    u = parse_unit("12:map:nw:a1.5@tensai!r64!kauto")
    assert (u.layer, u.kind, u.mode, u.k, u.direction, u.rank, u.kscale, u.neuron) == (12, "map", "nw", 1.5, "tensai", 64, "auto", None)
    assert u.label() == "L12 map nw a1.5 @tensai r64 kauto"
    assert spec_of(u) == "12:map:nw:a1.5@tensai!r64!kauto"
    v = parse_unit("7:map:nw:a2@-m")                    # 名前の先頭の - は α の符号に畳む
    assert (v.k, v.direction, v.rank, v.kscale) == (-2.0, "m", None, None)
    assert spec_of(parse_unit(spec_of(v))) == spec_of(v)
    with pytest.raises(GneError):
        parse_unit("12:map:nw:a1")                      # 写像の名前が無い


def test_recipe_yaml_and_validation(tmp_path):
    import yaml
    r = Recipe(units=[parse_unit("12:map:nw:a1@m!r8"), parse_unit("12:N5:nw:a1@d#k")])
    r.validate()
    assert [u.kind for u in r.nw_units] == ["map", "neuron"]
    d = r.to_dict()["units"]
    assert d[0]["kind"] == "map" and d[0]["mode"] == "nw" and d[0]["k"] == 1.0 and d[0]["direction"] == "m" and d[0]["rank"] == 8
    assert "rank" not in d[1]                           # ほかのユニットの記録(名前のハッシュ)は前の版と同じ
    assert "rank" not in Recipe(units=[parse_unit("3:5:+0.5")]).to_dict()["units"][0]
    r.save(tmp_path / "r.yaml")
    y = yaml.safe_load((tmp_path / "r.yaml").read_text())["units"][0]
    assert y == {"layer": 12, "kind": "map", "mode": "nw", "alpha": 1.0, "direction": "m", "rank": 8}
    assert Recipe.load(tmp_path / "r.yaml").units == r.units
    bad = parse_unit("12:map:nw:a1@m")
    bad.key = "k"
    with pytest.raises(GneError):
        Recipe(units=[bad]).validate()                  # 写像のユニットに鍵は書けない
    bad2 = parse_unit("12:map:nw:a1@m")
    bad2.rank = 0
    with pytest.raises(GneError):
        Recipe(units=[bad2]).validate()


def test_add_units_without_key():
    """鍵の既定が無いレシピにも、写像のユニットは足せる(鍵は写像のファイルが持つ)。同じ写像を 2 度は足せない。"""
    from gne.steer import add_units
    r, done = add_units(Recipe(units=[]), [parse_unit("12:map:nw:a1@m")])
    assert done[0]["action"] == "added"
    with pytest.raises(GneError):
        add_units(r, [parse_unit("12:map:nw:a2@m")])
    r2, done2 = add_units(r, [parse_unit("12:map:nw:a2@m")], replace=True)
    assert done2[0]["action"] == "replaced" and r2.units[0].k == 2.0


def _toy(seed=0, n=48, r_true=3, nt=400, nb=600):
    """作りものの行: 教える行は場面の向き e0 の成分が 1 前後、背景は 0 前後。値は階数 r_true の写像で作る。"""
    rng = np.random.default_rng(seed)
    Kt = rng.standard_normal((nt, n)) * 0.3
    Kb = rng.standard_normal((nb, n)) * 0.3
    Kt[:, 0] = 1.0 + rng.standard_normal(nt) * 0.05
    Kb[:, 0] = rng.standard_normal(nb) * 0.05
    Kt[:, 1] = Kb[:, 1] = 1.0                          # どの行でも 1 の成分(ほぼ 1 を返す鍵が拾う)
    W = rng.standard_normal((n, r_true)) @ rng.standard_normal((r_true, n))
    return Kt, Kt @ W.T, Kb, W


def test_solve_layer_recovers_gate_and_map():
    from gne.fishplus import gate_amount, solve_layer
    Kt, Vt, Kb, W = _toy()
    sol = solve_layer(Kt, Vt, np.ones(len(Kt)), Kb, rank=8, key_ridge=0.1, map_ridge=1e-6)
    g_t = gate_amount(Kt, sol["w_scene"], sol["w_one"], 0.4, 0.8, 16.0)[0]
    g_b, _, one_b = gate_amount(Kb, sol["w_scene"], sol["w_one"], 0.4, 0.8, 16.0)
    assert (g_t > 0.9).mean() > 0.95 and (g_b > 0.5).mean() < 0.02
    assert abs(one_b.mean() - 1.0) < 0.1
    assert sol["A"].shape[1] == Kt.shape[1] and sol["B"].shape[0] == Kt.shape[1]
    assert sol["A"].shape[0] == 3 and len(sol["sv"]) == 3   # 階数 3 の写像: 特異値がほぼ 0 の成分は保存しない
    P = (Kt @ sol["A"][:3].T) @ sol["B"][:, :3].T
    assert np.linalg.norm(P - Vt) / np.linalg.norm(Vt) < 1e-3
    np.testing.assert_allclose(sol["rms"], np.sqrt(((Kt @ sol["A"].T) ** 2).mean(0)), rtol=1e-9)


def test_solve_layer_primal_equals_dual():
    """行が次元より多いときと少ないときで、解き方(次元 × 次元 / 行 × 行)が違う。同じ行なら同じ写像になる。"""
    from gne.fishplus import solve_layer
    Kt, Vt, Kb, _ = _toy(n=24, nt=20, nb=40)
    w = np.linspace(1.0, 3.0, len(Kt))
    dual = solve_layer(Kt, Vt, w, Kb, rank=24, key_ridge=0.1, map_ridge=0.3)
    A = Kt * np.sqrt(w)[:, None]
    C = A.T @ A
    Wp = np.linalg.solve(C + 0.3 * np.trace(C) / len(Kt) * np.eye(24), A.T @ (Vt * np.sqrt(w)[:, None])).T
    np.testing.assert_allclose(dual["B"] @ dual["A"], Wp, atol=1e-8 * np.abs(Wp).max())


def test_parts_sum_is_gate_times_map(tmp_path):
    """成分ごとの 2 個のニューロン(SwiGLU: silu(ゲートの行·x) × 入力の行·x × 出力の列)の和 = ゲートの開き × (B_r A_r x) × α。
    kk(活性を小さくする倍率)を掛けても和は同じ。ファイルに書いて読み直しても同じ。"""
    from gne.fishplus import MapSet, gate_amount, map_parts, solve_layer
    from gne.nwrite import silu
    Kt, Vt, Kb, _ = _toy(seed=1, r_true=9)
    sol = solve_layer(Kt, Vt, np.ones(len(Kt)), Kb, rank=6, key_ridge=0.1, map_ridge=0.3)
    m = MapSet("toy", "model", 0.4, 0.8, 16.0, layers={5: {**{k: sol[k] for k in ("w_scene", "w_one", "A", "B", "rms")},
                                                           "neurons": list(range(100, 112))}})
    m = MapSet.load(m.save(tmp_path / "toy.npz"))
    assert m.rank(5) == 6 and m.layers[5]["neurons"] == list(range(100, 112))
    X = np.concatenate([Kt[:50], Kb[:50]])
    g = gate_amount(X, m.layers[5]["w_scene"], m.layers[5]["w_one"], 0.4, 0.8, 16.0)[0]
    for rank, alpha, kk in ((6, 1.0, 1.0), (4, -0.5, 1.0), (6, 2.0, 7.0)):
        parts = map_parts(m, 5, rank, alpha, kk)
        assert [p[0] for p in parts] == list(range(100, 100 + 2 * rank))
        out = sum(np.outer(silu(X @ gate) * (X @ up), down) for _, gate, up, down, _ in parts)
        want = alpha * (g[:, None] * (X @ m.layers[5]["A"][:rank].T)) @ m.layers[5]["B"][:, :rank].T
        np.testing.assert_allclose(out, want, atol=1e-4 * np.abs(want).max())      # float32 で保存した分のずれ
    with pytest.raises(GneError):
        map_parts(m, 5, 7, 1.0)                         # 保存した階数より大きい
    with pytest.raises(GneError):
        m.layer(6)


# --- モデルあり ------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not MODEL.exists():
        pytest.skip("モデルがありません")
    from gne.api import Session
    d = tmp_path_factory.mktemp("fishplus")
    cpath = d / "fp_test.json"
    cpath.write_text(json.dumps(CONTRAST, ensure_ascii=False))
    s = Session(MODEL, root=d / "root", n_gpu_layers=NGL, n_ctx=1024)
    out = {"s": s, "contrast": cpath, "dir": d,
           "map": s.nw_map_build(cpath, layers=[10, 14], name="fp", rank=6, max_tokens=20, thinking=False)}
    yield out
    s.close()


def test_build_map(built):
    d, s = built["map"], built["s"]
    assert d["name"] == "fp" and Path(d["path"]).exists()
    assert d["questions_fit"] == 4 and d["questions_held_out"] == 4 and d["background_fit"] == 3 and d["background_held_out"] == 3
    assert 0 < d["decisive"] <= d["positions"] and d["neurons_from"] == "least_active"
    assert [x["layer"] for x in d["layers"]] == [10, 14]
    for row in d["layers"]:
        assert row["rank"] == 6 and row["unit"] == f"{row['layer']}:map:nw:a1@fp"
        st = row["held_out"]
        assert st["gate_open_decisive"] > st["gate_open_background"]
        assert [r["rank"] for r in st["ranks"]] == [4, 6] and all(-1 <= r["cos"] <= 1 for r in st["ranks"])
    m = s.nw_map("fp")
    assert sorted(m.layers) == [10, 14] and m.rank(10) == 6 and len(set(m.layers[10]["neurons"])) == 12
    assert m.info["contrast"] == "fp_test" and m.info["thinking"] is False
    assert [x["name"] for x in s.nw_maps()] == ["fp"]
    with pytest.raises(GneError) as e:
        s.nw_map("nope")
    assert e.value.code == "NO_SUCH_MAP"


def test_given_neurons_and_bad_contrast(built):
    s = built["s"]
    js = list(range(40, 48))
    d = s.nw_map_build(built["contrast"], layers=[12], name="fp_n", rank=4, max_tokens=12, thinking=False, neurons={12: js})
    assert d["neurons_from"] == "given" and s.nw_map("fp_n").layers[12]["neurons"] == js
    with pytest.raises(GneError):
        s.nw_map_build(built["contrast"], layers=[12], name="fp_n2", rank=4, max_tokens=12, thinking=False, neurons={12: js[:3]})
    for drop in ("system_a", "dont_touch"):
        p = built["dir"] / f"no_{drop}.json"
        p.write_text(json.dumps({k: v for k, v in CONTRAST.items() if k != drop}))
        with pytest.raises(GneError) as e:
            s.nw_map_build(p, layers=[12], name="x", rank=4)
        assert e.value.code == "BAD_CONTRAST"
    with pytest.raises(GneError):
        s.nw_map_build(built["contrast"], layers=[s.weights.n_main - 1], name="x", rank=4)      # 最終層は使えない


def test_verify_and_lora(built):
    """写像のユニットの LoRA が式どおりに動く。ふつうの nw のユニットと同じニューロンを使うと断る。階数を変えると別の LoRA。"""
    s = built["s"]
    r = s.recipe(units=["14:map:nw:a1@fp"])
    v = s.nw_verify(r, contrast=str(built["contrast"]), n_prompts=3, max_tokens=12)
    assert v["ok"], v["layers"]
    assert len(v["layers"][0]["neurons"]) == 12
    p6, p4 = s.nw_lora(r), s.nw_lora(s.recipe(units=["14:map:nw:a1@fp!r4"]))
    assert p6 != p4 and p6.exists() and p4.exists()
    both = s.recipe(units=["10:map:nw:a1@fp", "14:map:nw:a0.5@fp!r4!kauto"])
    assert s.loras_for(both) if hasattr(s, "loras_for") else s.nw_lora(both)
    j = s.nw_map("fp").layers[14]["neurons"][0]
    with pytest.raises(GneError):                       # 写像が使うニューロンを、別のユニットでも上書きしようとした
        s.recipe(units=["14:map:nw:a1@fp", f"14:N{j}:nw:a1@fp#k"])
    assert s.unit_check("14:map:nw:a1@fp")["ok"] if hasattr(s, "unit_check") else True


def test_check_map_and_export(built):
    s = built["s"]
    r = s.recipe(units=["14:map:nw:a1@fp"])
    d = s.nw_map_check(r, built["contrast"], max_tokens=20, replies=2, reply_tokens=12, thinking=False)
    assert d["questions"] == 4 and d["decisive"] > 0 and d["measured_layer"] == 14
    assert 0 <= d["taught_top1_base"] <= 1 and 0 <= d["taught_top1"] <= 1 and 0 <= d["background_flip"] <= 1
    assert d["taught_top1"] >= d["taught_top1_base"]
    assert set(d["groups"]) == {"tasks", "words"} and d["cos"] > 0 and d["scale_to_match"] > 0
    assert [x["group"] for x in d["replies"]][:2] == ["scene", "scene"] and all("reply" in x and "base" in x for x in d["replies"])
    assert "taught" in d["replies"][0] and any(x["group"].startswith("dont_touch:") for x in d["replies"])
    out = s.nw_export(r, built["dir"] / "fp.lora.gguf")
    assert Path(out["path"]).exists() and out["nw"][0]["form"] == "map" and out["nw"][0]["rank"] == 6 and len(out["nw"][0]["neurons"]) == 12
    with pytest.raises(GneError):
        s._no_nw(r, bake=True)                          # 焼き込みは無い(nw のほかのユニットと同じ)
    with pytest.raises(GneError):                       # 写像のユニットだけのレシピは、足した量の表(nw check)では測らない
        s.nw_check(r, str(built["contrast"]), max_tokens=8)
    with pytest.raises(GneError):
        s.nw_map_check(s.recipe(units=["14:N5:x2"]), built["contrast"])


def test_jobs_registered():
    from gne import jobs
    src = Path(jobs.__file__).read_text()
    assert '"nw_map":' in src and '"nw_map_check":' in src
