"""CHiPS 学習なし改善 (v2) と Nanbeige num_loops=2・旧手法互換の単体テスト(モデル不要)。"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gne.api import GneError, Session
from gne.direction import DirectionSet
from gne.headproj import ProjBuilder, ProjHead, b_orth_row, build_subspace_dirs
from gne.loop import plan_from_num_loops, plan_of
from gne.unitwrites import allocate_units, screen_indirect_layers, verify_rows


# --- 1. Nanbeige num_loops=2 ---------------------------------------------------------------------------

def test_nanbeige_num_loops_plan():
    kv = {
        "general.architecture": "nanbeige",
        "nanbeige.block_count": 22,
        "nanbeige.num_loops": 2,
    }
    p = plan_from_num_loops(kv.get, "nanbeige")
    assert p is not None
    assert p.has_mhc is False
    assert p.n_layer == 44
    assert (p.lo1, p.hi1, p.lo2, p.hi2, p.shift) == (0, 21, 22, 44, 22)
    assert p.stored(0) == 0 and p.stored(21) == 21
    assert p.stored(22) == 0 and p.stored(43) == 21
    assert p.visit(0) == 1 and p.visit(21) == 1
    assert p.visit(22) == 2 and p.visit(43) == 2
    assert p.visits(0) == [0, 22]
    assert p.visits(21) == [21, 43]
    # plan_of からも同じ計画が返る
    assert plan_of(kv.get, "nanbeige") == p
    # num_loops=1 や未設定では None
    assert plan_from_num_loops({"nanbeige.block_count": 22, "nanbeige.num_loops": 1}.get, "nanbeige") is None
    assert plan_from_num_loops({"llama.block_count": 32}.get, "llama") is None


# --- 2. B 側直交 Ridge 射影 (b_orth_row) ---------------------------------------------------------------

def test_b_orth_row_identity_at_zero_ridge():
    rng = np.random.default_rng(0)
    w = rng.normal(size=32)
    xb = rng.normal(size=(20, 32))
    out = b_orth_row(w, xb, ridge=0.0)
    np.testing.assert_allclose(out, w, atol=1e-10)


def test_b_orth_row_suppresses_b_and_preserves_a():
    rng = np.random.default_rng(1)
    d = 64
    # B 側入力は前 8 次元に強く偏り、A 側平均は後半の直交成分を持つ
    B_basis = np.eye(d)[:8]
    X_b = rng.normal(size=(40, 8)) @ B_basis + 0.01 * rng.normal(size=(40, d))
    mu_a = np.zeros(d)
    mu_a[0] = 0.5
    mu_a[16] = 2.0
    w = np.zeros(d)
    w[:8] = 1.0
    w[16] = 1.0

    w_orth = b_orth_row(w, X_b, ridge=50.0, mu_a=mu_a)
    b_norm_plain = float(np.linalg.norm(X_b @ w))
    b_norm_orth = float(np.linalg.norm(X_b @ w_orth))
    # B 側入力への反応が大幅に抑制される
    assert b_norm_orth < 0.25 * b_norm_plain
    # A 側平均のドット積は保たれる
    assert abs(float(mu_a @ w_orth) - float(mu_a @ w)) < 0.2 * abs(float(mu_a @ w))


def test_b_orth_row_rank_saturated_no_collapse():
    """m > d (サンプル数が次元を上回る) でも Woodbury Ridge は 0 崩壊しない。"""
    rng = np.random.default_rng(2)
    d, m = 24, 120
    X_b = rng.normal(size=(m, d))
    X_b[:, :4] *= 5.0
    w = rng.normal(size=d)
    mu_a = np.zeros(d)
    mu_a[10] = 3.0
    out = b_orth_row(w, X_b, ridge=10.0, mu_a=mu_a)
    assert np.isfinite(out).all()
    assert float(np.linalg.norm(out)) > 0.1 * float(np.linalg.norm(w))
    # B 側が強い前 4 次元は残りの次元より相対的に強く縮む
    ratio_front = float(np.linalg.norm(out[:4]) / (np.linalg.norm(w[:4]) + 1e-9))
    ratio_back = float(np.linalg.norm(out[4:]) / (np.linalg.norm(w[4:]) + 1e-9))
    assert ratio_front < 0.6 * ratio_back


# --- 3. 複数方向 rank-k 部分空間 (build_subspace_dirs) --------------------------------------------------

def test_build_subspace_dirs_orthogonal_and_sn_filtered():
    rng = np.random.default_rng(3)
    d = 32
    r1 = np.zeros(d, np.float32)
    r1[0] = 1.0
    r2_true = np.zeros(d, np.float32)
    r2_true[1] = 1.0
    ds = DirectionSet("d", Path("d.npz"), {0: r1}, {}, {})
    # A 側は r1 + r2_true の両方に強い成分、B 側は r3 にだけ強いノイズ
    n = 30
    res_a = {0: np.outer(rng.normal(2.0, 0.2, n), r1) + np.outer(rng.normal(0.0, 3.0, n), r2_true) + 0.05 * rng.normal(size=(n, d))}
    r3 = np.zeros(d, np.float32)
    r3[2] = 1.0
    res_b = {0: np.outer(rng.normal(0.0, 4.0, n), r3) + 0.05 * rng.normal(size=(n, d))}

    # rank=1 は空
    assert build_subspace_dirs(res_a, res_b, ds, rank=1) == {}

    ex = build_subspace_dirs(res_a, res_b, ds, rank=3, sn_min=2.0)
    assert 0 in ex
    vecs = ex[0]
    assert vecs.shape[0] >= 1 and vecs.shape[1] == d
    # r1 と直交、単位ノルム、r2_true とほぼ平行
    for v in vecs:
        assert abs(float(v @ r1)) < 1e-5
        assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5
    assert abs(float(vecs[0] @ r2_true)) > 0.98
    # B 側ノイズ軸 r3 は sn_min で除外される
    for v in vecs:
        assert abs(float(v @ r3)) < 0.2


# --- 4. ProjBuilder (plain / b_orth / subspace_rank) ---------------------------------------------------

class _FakeWeights:
    def __init__(self, W_attn: np.ndarray, W_ffn: np.ndarray, d_model: int, n_head: int, head_dim: int):
        self._W = {"blk.0.attn_output.weight": W_attn.astype(np.float32),
                   "blk.0.ffn_down.weight": W_ffn.astype(np.float32)}
        li = SimpleNamespace(index=0, mixer="attention", n_head=n_head, head_dim=head_dim,
                             post_norm_mixer="", post_norm_ffn="", head_writer="blk.0.attn_output.weight",
                             ffn_down="blk.0.ffn_down.weight")
        self.arch = SimpleNamespace(layers=[li])
        self.meta = SimpleNamespace(n_embd=d_model)
        self.loop = None
        self.n_main = 1

    def stored(self, L: int) -> int:
        return L

    def has(self, name: str) -> bool:
        return name in self._W

    def tensor(self, name: str) -> np.ndarray:
        return self._W[name]

    def has_tensor(self, name: str) -> bool:
        return name in self._W

    def head_writer_matrix(self, L: int) -> np.ndarray:
        return self._W[f"blk.{L}.attn_output.weight"]

    def down_matrix(self, L: int) -> np.ndarray:
        return self._W[f"blk.{L}.ffn_down.weight"]

    def head_block(self, L: int, h: int) -> tuple[str, int, int]:
        hd = self.arch.layers[L].head_dim
        return f"blk.{L}.attn_output.weight", h * hd, (h + 1) * hd


def test_proj_builder_plain_vs_b_orth_and_subspace():
    rng = np.random.default_rng(4)
    d_model, n_head, head_dim = 16, 2, 8
    W_attn = rng.normal(size=(d_model, n_head * head_dim)).astype(np.float32)
    W_ffn = rng.normal(size=(d_model, 12)).astype(np.float32)
    fw = _FakeWeights(W_attn, W_ffn, d_model, n_head, head_dim)

    r1 = np.zeros(d_model, np.float32)
    r1[0] = 1.0
    r2 = np.zeros(d_model, np.float32)
    r2[1] = 1.0
    ds = DirectionSet("ref", Path("ref.npz"), {0: r1}, {}, {})

    # B 側入力はヘッド 0 の前 2 次元に強く偏る、A 側平均は後半次元
    X_b = np.zeros((32, n_head * head_dim), np.float32)
    X_b[:, :2] = rng.normal(scale=4.0, size=(32, 2))
    X_b[:, 2:head_dim] = rng.normal(scale=0.05, size=(32, head_dim - 2))
    mu_a = np.zeros(n_head * head_dim, np.float32)
    mu_a[4:head_dim] = 2.0

    # Legacy plain (rank 1)
    pb_plain = ProjBuilder(fw, lambda _n: ds, correction=False)
    t_plain = pb_plain.tensors([ProjHead(0, 0, 1.0, "ref", "head")])
    A_p, B_p = t_plain["blk.0.attn_output.weight"]
    assert A_p.shape == (1, n_head * head_dim) and B_p.shape == (d_model, 1)

    # b_orth (rank 1)
    pb_orth = ProjBuilder(fw, lambda _n: ds, correction=False, proj_mode="b_orth",
                          b_inputs={(0, "head"): X_b}, a_means={(0, "head"): mu_a}, b_orth_ridge=50.0)
    t_orth = pb_orth.tensors([ProjHead(0, 0, 1.0, "ref", "head")])
    A_o, B_o = t_orth["blk.0.attn_output.weight"]
    assert A_o.shape == (1, n_head * head_dim)
    # B 側入力を通したときの ΔW 出力が plain より大幅に小さい
    dW_p = B_p @ A_p
    dW_o = B_o @ A_o
    assert float(np.linalg.norm(X_b @ dW_o.T)) < 0.25 * float(np.linalg.norm(X_b @ dW_p.T))
    # A 側平均に対する r1 方向の打ち消しは保たれる
    eff_p = float(r1 @ (dW_p @ mu_a))
    eff_o = float(r1 @ (dW_o @ mu_a))
    assert abs(eff_o - eff_p) < 0.25 * abs(eff_p) + 1e-5

    # subspace_rank=2 (r1 + r2)
    pb_sub = ProjBuilder(fw, lambda _n: ds, correction=False, proj_mode="plain",
                         extra_dirs={0: r2[None, :]}, subspace_rank=2, subspace_scale=0.7)
    t_sub = pb_sub.tensors([ProjHead(0, 0, 1.0, "ref", "head")])
    A_s, B_s = t_sub["blk.0.attn_output.weight"]
    assert A_s.shape == (2, n_head * head_dim) and B_s.shape == (d_model, 2)
    # B の列同士が直交し、r1 と r2 両方を消去する
    assert abs(float(B_s[:, 0] @ B_s[:, 1])) < 1e-5
    dW_s = B_s @ A_s
    x_test = np.zeros(n_head * head_dim, np.float32)
    x_test[:head_dim] = rng.normal(size=head_dim)
    y_orig = W_attn @ x_test
    y_new = y_orig + dW_s @ x_test
    # r1 は s=1.0 で完全消去、r2 は 0.7 倍縮小
    assert abs(float(r1 @ y_new)) < 1e-5
    assert abs(float(r2 @ y_new) - 0.3 * float(r2 @ y_orig)) < 1e-5


# --- 5. 種別バランス検証候補選び (verify_rows balanced) ------------------------------------------------

def test_verify_rows_balanced_vs_legacy():
    rows = (
        [{"label": f"L{i}:ffn", "layer": i, "index": -1, "kind": "layer_mlp", "score": 100.0 - i} for i in range(10)]
        + [{"label": f"L{i}:H0", "layer": i, "index": 0, "kind": "attn", "score": 10.0 - 0.1 * i} for i in range(10)]
        + [{"label": f"L{i}:H1", "layer": i, "index": 1, "kind": "linear", "score": 5.0 - 0.1 * i} for i in range(10)]
        + [{"label": f"L{i}:N0", "layer": i, "index": 0, "kind": "neuron", "score": 1.0 - 0.01 * i} for i in range(10)]
    )
    # Legacy (balanced=False): 上位 8 個は全て layer_mlp になる
    leg = verify_rows(rows, top=8, sample=0, balanced=False)
    assert len(leg) == 8
    assert all(r["kind"] == "layer_mlp" for r in leg)

    # Balanced (balanced=True): 4 種別から均等に 2 個ずつ選ばれる
    bal = verify_rows(rows, top=8, sample=0, balanced=True)
    assert len(bal) == 8
    counts = {k: sum(1 for r in bal if r["kind"] == k) for k in ("layer_mlp", "attn", "linear", "neuron")}
    assert counts == {"layer_mlp": 2, "attn": 2, "linear": 2, "neuron": 2}


# --- 6. 動的ハード例 OMP 配分 (allocate_units alloc_mode="omp") ----------------------------------------

class _MockAllocEnv:
    """3 候補部品 (U0, U1, U2) での OMP vs static 選択を高速に検証するモック環境。"""

    def __init__(self, tmp_path: Path, unit_drops: dict[tuple[int, int], np.ndarray]):
        self.tmp_path = tmp_path
        self.unit_drops = unit_drops
        self.base_a = np.array([10.0, 10.0, 10.0, 10.0], np.float64)
        self.base_b = np.array([0.0, 0.0], np.float64)
        self.r = {5: np.array([1.0, 0.0, 0.0, 0.0], np.float32)}
        self.b_resid = {5: [np.ones((1, 4), np.float32), np.ones((1, 4), np.float32)]}

        layers = [SimpleNamespace(index=L, mixer="attention", n_head=4, head_dim=4, ffn="dense",
                                  head_writer=f"blk.{L}.attn_output.weight",
                                  ffn_down=f"blk.{L}.ffn_down.weight",
                                  post_norm_mixer="", post_norm_ffn="") for L in range(6)]
        self.weights = SimpleNamespace(arch=SimpleNamespace(layers=layers), loop=None, n_main=6,
                                       stored=lambda L: L, has_tensor=lambda _name: False)
        self.meta = SimpleNamespace(model_id="mock")
        self.store = SimpleNamespace(heads_dir=lambda _mid: tmp_path)
        self.proj_correction = True
        self.engine = SimpleNamespace()
        self.ds = DirectionSet("ref", Path("ref.npz"), {5: self.r[5]}, {}, {})
        self.cs = SimpleNamespace(sha="deadbeef")
        self.scorer = SimpleNamespace(
            n=lambda s: len(self.base_a) if s == "A" else len(self.base_b),
            positions="last", subset="all",
            prompts_side={"A": [f"q{i}" for i in range(4)], "B": ["b0", "b1"]},
            index_side={"A": [0, 1, 2, 3], "B": [0, 1]},
            r=self.r,
            run=self._run_scorer,
        )
        self.builder = SimpleNamespace(
            proj_mode="plain", subspace_rank=1, correction=False,
            tensors=lambda heads: heads,
        )

        @contextmanager
        def _use(heads):
            yield heads

        self.st = SimpleNamespace(
            ds=self.ds, cs=self.cs, scorer=self.scorer, score_layers=[5], primary=5,
            builder=self.builder, tmp=SimpleNamespace(use=_use), b_idx=[0, 1],
            base={"A": {5: self.base_a.copy()}, "B": {5: self.base_b.copy()}, "B_resid": self.b_resid},
        )

    def _run_scorer(self, heads, sides="AB", which=None, keep=False):
        a_vals = self.base_a.copy()
        if heads:
            for u in heads:
                drop = self.unit_drops.get((u.layer, u.head))
                if drop is not None:
                    a_vals = np.maximum(0.0, a_vals - float(u.s) * drop)
        out = {}
        if "A" in sides:
            idx = (which or {}).get("A")
            va = a_vals if idx is None else a_vals[list(idx)]
            out["A"] = {"values": {5: va}}
        if "B" in sides:
            out["B"] = {"values": {5: self.base_b.copy()}, **({"resid": self.b_resid} if keep else {})}
        return out


def test_allocate_units_omp_picks_complementary_unit(tmp_path):
    # U0=(1,0) と U1=(2,0) は例 [0,1] をカバー(重複)、U2=(3,0) は例 [2,3] をカバー(補完)
    unit_drops = {
        (1, 0): np.array([10.0, 10.0, 0.0, 0.0]),
        (2, 0): np.array([10.0, 10.0, 0.0, 0.0]),
        (3, 0): np.array([0.0, 0.0, 10.0, 10.0]),
    }
    verified = [
        {"label": "1:H0", "layer": 1, "index": 0, "kind": "attn", "effect": 5.0, "excluded": False},
        {"label": "2:H0", "layer": 2, "index": 0, "kind": "attn", "effect": 4.9, "excluded": False},
        {"label": "3:H0", "layer": 3, "index": 0, "kind": "attn", "effect": 4.8, "excluded": False},
    ]
    unit_q_a = {
        "1:H0": np.array([10.0, 10.0, 0.0, 0.0]),
        "2:H0": np.array([10.0, 10.0, 0.0, 0.0]),
        "3:H0": np.array([0.0, 0.0, 10.0, 10.0]),
    }

    # static: 1:H0 → 2:H0(不採用: 既に 0 で効果なし) → 3:H0(採用) の 3 手かかる
    env_s = _MockAllocEnv(tmp_path / "static", unit_drops)
    (tmp_path / "static").mkdir()
    res_s = allocate_units(env_s, env_s.st, verified, target=1.0, n_units=(2,), name="s", alloc_mode="static")
    assert [t["label"] for t in res_s["trace"]] == ["1:H0", "2:H0", "3:H0"]
    assert res_s["trace"][1]["accepted"] is False
    assert res_s["alloc_mode"] == "static"

    # omp: 1:H0 で例 [0,1] が目標以下 → 残る例 [2,3] での書き込みが高い 3:H0 を即 2 手目で選ぶ(2:H0 を無駄撃ちしない!)
    env_o = _MockAllocEnv(tmp_path / "omp", unit_drops)
    (tmp_path / "omp").mkdir()
    res_o = allocate_units(env_o, env_o.st, verified, target=1.0, n_units=(2,), name="o",
                           alloc_mode="omp", unit_q_a=unit_q_a)
    assert [t["label"] for t in res_o["trace"]] == ["1:H0", "3:H0"]
    assert all(t["accepted"] for t in res_o["trace"])
    assert res_o["alloc_mode"] == "omp"


# --- 7. 間接上流トリガー層スクリーニング (screen_indirect_layers) --------------------------------------

def test_screen_indirect_layers_catches_upstream_trigger(tmp_path):
    # 層 1 の注意 (layer_attn) だけ大きな因果効果を持つ
    unit_drops = {(1, -1): np.array([8.0, 8.0, 8.0, 8.0])}
    env = _MockAllocEnv(tmp_path, unit_drops)
    # st.measure もサポートさせる
    def _measure(heads):
        g = env._run_scorer(heads, sides="AB", keep=True)
        return {"A": g["A"]["values"], "B": g["B"]["values"], "B_resid": g["B"]["resid"]}
    env.st.measure = _measure

    rows = [
        {"label": "1:H0", "layer": 1, "index": 0, "kind": "attn", "score": 0.2},
        {"label": "1:H1", "layer": 1, "index": 1, "kind": "attn", "score": 0.1},
        {"label": "3:H0", "layer": 3, "index": 0, "kind": "attn", "score": 5.0},
    ]
    ind = screen_indirect_layers(env, env.st, rows, existing_labels={"3:H0"}, top_layers=1, per_layer=4)
    assert {"layer": 1, "kind": "layer_attn"} in ind["top_layers"]
    added_labels = {r["label"] for r in ind["extra_rows"]}
    assert "1:H0" in added_labels and "1:H1" in added_labels
    assert "3:H0" not in added_labels


# --- 8. --chips-v2 プリセット・旧既定互換・バリデーション・CLI 表示 ------------------------------------

def test_chips_v2_defaults_and_validation():
    # 旧手法既定がそのまま残っていること
    pw = Session.PIPELINE_WRITES
    assert pw["chips_v2"] is False
    assert pw["proj_mode"] == "plain"
    assert pw["subspace_rank"] == 1
    assert pw["protect_think"] is False
    assert pw["score_mode"] == "raw"
    assert pw["balanced_kinds"] is False
    assert pw["indirect_screen"] is False
    assert pw["alloc_mode"] == "static"
    assert pw["post_norm_writes"] is False
    assert pw["unit_kinds"] == "heads"

    # CHIPS_V2_PRESET の全キーが PIPELINE_WRITES に存在すること
    assert set(Session.CHIPS_V2_PRESET).issubset(set(pw))
    assert Session.CHIPS_V2_PRESET["proj_mode"] == "b_orth"
    assert Session.CHIPS_V2_PRESET["subspace_rank"] == 2
    assert Session.CHIPS_V2_PRESET["protect_think"] is True
    assert Session.CHIPS_V2_PRESET["score_mode"] == "sn"
    assert Session.CHIPS_V2_PRESET["balanced_kinds"] is True
    assert Session.CHIPS_V2_PRESET["indirect_screen"] is True
    assert Session.CHIPS_V2_PRESET["alloc_mode"] == "omp"
    assert Session.CHIPS_V2_PRESET["post_norm_writes"] is True

    # バリデーションの異常値検出
    dummy = Session.__new__(Session)
    base_pipe = {**Session.PIPELINE_DEFAULTS, **Session.PIPELINE_WRITES}
    dummy._pipeline_precheck(base_pipe)
    for bad in (
        {"proj_mode": "invalid"},
        {"b_orth_ridge": -1.0},
        {"subspace_rank": 0},
        {"score_mode": "bad"},
        {"alloc_mode": "bad"},
    ):
        with pytest.raises(GneError):
            dummy._pipeline_precheck({**base_pipe, **bad})

    # post_norm_writes=True のときは _rank_fallback で rank causal へ落とさない
    pn_layer = SimpleNamespace(index=0, mixer="attention", post_norm_mixer="rms")
    dummy.weights = SimpleNamespace(arch=SimpleNamespace(layers=[pn_layer]), n_main=1)
    dummy.meta = SimpleNamespace(arch="gemma3")
    p_leg = dict(base_pipe)
    assert dummy._rank_fallback(p_leg, rank_given=False) is not None
    assert p_leg["rank"] == "causal"
    p_v2 = {**base_pipe, "post_norm_writes": True}
    assert dummy._rank_fallback(p_v2, rank_given=False) is None
    assert p_v2["rank"] == "writes"


# --- 9. Recipe proj_lora / proj_lora_scale & load_lora_tensors & UI wiring --------------------------------

def test_recipe_proj_lora_roundtrip_and_legacy_compat(tmp_path):
    from gne.steer import Recipe, Unit

    u = Unit(layer=4, neuron=None, dose=0.0, kind="ffn", mode="proj", k=1.0, direction="refusal")
    # 1. Legacy recipe (proj_lora=None): YAML に proj_lora / proj_lora_scale を一切書かないこと
    r_leg = Recipe(model_id="m", units=[u])
    p_leg = tmp_path / "legacy.yaml"
    r_leg.save(p_leg)
    raw_leg = p_leg.read_text(encoding="utf-8")
    assert "proj_lora" not in raw_leg
    loaded_leg = Recipe.load(p_leg)
    assert loaded_leg.proj_lora is None
    assert loaded_leg.proj_lora_scale == 1.0

    # 2. CHiPS v2 recipe (proj_lora あり): 保存・読込・scaled・to_dict・like が全て保たれること
    lora_path = str(tmp_path / "v2.lora.gguf")
    r_v2 = Recipe(model_id="m", units=[u], proj_lora=lora_path, proj_lora_scale=1.0)
    r_scaled = r_v2.scaled(1.5)
    assert r_scaled.proj_lora == lora_path
    assert r_scaled.proj_lora_scale == pytest.approx(1.5)
    assert r_scaled.units[0].k == pytest.approx(1.5)

    p_v2 = tmp_path / "v2.yaml"
    r_scaled.save(p_v2)
    loaded_v2 = Recipe.load(p_v2)
    assert loaded_v2.proj_lora == lora_path
    assert loaded_v2.proj_lora_scale == pytest.approx(1.5)
    d = loaded_v2.to_dict()
    assert d["proj_lora"] == lora_path
    assert d["proj_lora_scale"] == pytest.approx(1.5)
    r_like = loaded_v2.like([u])
    assert r_like.proj_lora == lora_path
    assert r_like.proj_lora_scale == pytest.approx(1.5)


def test_load_lora_tensors_roundtrip(tmp_path):
    from gne.ablate import write_lora_tensors
    from gne.headproj import load_lora_tensors

    rng = np.random.default_rng(7)
    A = rng.standard_normal((2, 8)).astype(np.float32)
    B = rng.standard_normal((12, 2)).astype(np.float32)
    out = tmp_path / "test.lora.gguf"
    dummy_w = SimpleNamespace(meta=SimpleNamespace(arch="llama", model_id="test-id"), loop=None)
    write_lora_tensors(dummy_w, {"blk.3.ffn_down.weight": (A, B)}, out, name="test-v2")
    loaded = load_lora_tensors(out, scale=1.5)
    assert set(loaded) == {"blk.3.ffn_down.weight"}
    A2, B2 = loaded["blk.3.ffn_down.weight"]
    assert A2.shape == A.shape and B2.shape == B.shape
    np.testing.assert_allclose(A2, A, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(B2, 1.5 * B, rtol=1e-5, atol=1e-6)


def test_session_lora_for_prefers_existing_proj_lora(tmp_path):
    from gne.steer import Recipe, Unit

    lora_file = tmp_path / "v2.lora.gguf"
    lora_file.write_bytes(b"dummy")
    dummy = Session.__new__(Session)
    dummy.weights = SimpleNamespace(inkling=None)
    dummy.proj_correction = False
    u = Unit(layer=2, neuron=None, dose=0.0, kind="ffn", mode="proj", k=1.0, direction="d")

    r_v2 = Recipe(model_id="m", units=[u], proj_lora=str(lora_file), proj_lora_scale=1.5)
    assert dummy._lora_for(r_v2) == [(str(lora_file), 1.5)]

    # proj_lora が指定されていない従来レシピは _lora_for 内で proj_lora() へフォールバックする
    called = []
    dummy.proj_lora = lambda rec, **kw: (called.append(rec), tmp_path / "plain.lora.gguf")[1]
    r_leg = Recipe(model_id="m", units=[u])
    assert dummy._lora_for(r_leg) == [(str(tmp_path / "plain.lora.gguf"), 1.0)]
    assert len(called) == 1


def test_ui_pipeline_js_has_all_chips_v2_keys_and_en_i18n():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    pipe_js = (root / "gne/ui/static/pipeline.js").read_text(encoding="utf-8")
    en_js = (root / "gne/ui/static/i18n_en.js").read_text(encoding="utf-8")
    en_keys = set(re.findall(r'"((?:[^"\\]|\\.)+)"\s*:', en_js))

    # Session.CHIPS_V2_PRESET の全キー + chips_v2 が pipeline.js の PIPE_KEYS / DEFAULTS に含まれていること
    for k in ("chips_v2", *Session.CHIPS_V2_PRESET):
        assert f'"{k}"' in pipe_js or f"{k}:" in pipe_js, f"{k} missing in pipeline.js"

    # 追加した UI 文言がすべて i18n_en.js に翻訳済みであること
    for rel in ("gne/ui/static/pipeline.js", "gne/ui/static/recipe.js", "gne/ui/static/chat.js"):
        txt = (root / rel).read_text(encoding="utf-8")
        used = set(re.findall(r'\btr?\(\s*"((?:[^"\\]|\\.)+)"', txt))
        missing = used - en_keys
        assert not missing, f"{rel} has untranslated keys: {sorted(missing)}"
