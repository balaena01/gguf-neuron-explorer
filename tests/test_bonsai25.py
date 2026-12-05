"""prism.hadamard(Ternary-Bonsai 2.5): 回して保存した重みを元の向きで読む計算と、Q2_0 の 3 値のまま射影の編集を書く丸め。

モデル不要: 正規化アダマール行列(llama.cpp と同じ作り方)・高速変換・往復・符号と GDN の並べ替え・行列積の一致、回した行列で
作った射影が元の向きの射影と同じこと、3 値の格子の上の丸め(編集が残り、触る列だけが変わる)。
実モデル(GNE_TEST_BONSAI25 に GGUF、mainline の libllama を LLAMA_CPP_LIB_PATH で): 書き込みの行列の出力を元の向きの重みで
計算し直せること、射影の LoRA で s=1 なら部品の成分が 0・s=2 なら反転し、ほかは変わらないこと、元の大きさのままの焼き込みの数。
"""
import os
from pathlib import Path

import numpy as np
import pytest

from gne.hadamard import Hadamard, fwht, gdn_tiled_order, hadamard_matrix
from gne.inkling_bake import basis, decode, encode, solve_columns

MODEL = os.environ.get("GNE_TEST_BONSAI25", "")


def _h(n_in=96, block=32, perm=True, seed=0):
    rng = np.random.default_rng(seed)
    s = np.where(rng.random(n_in) < 0.5, -1.0, 1.0).astype(np.float32)
    return Hadamard(1, block, {n_in: s}, {"blk.0.ssm_out.weight", "blk.0.ffn_down.weight"}, {"token_embd.weight"},
                    perm, (12, 4)), rng


def test_hadamard_matches_llama_cpp_and_is_orthogonal():
    H = hadamard_matrix(16)
    assert np.abs(H @ H - np.eye(16)).max() < 1e-6 and np.abs(H - H.T).max() == 0      # 対称で H·H = I
    assert H[0, 0] > 0 and H[3, 5] < 0 and H[3, 4] > 0                                     # (−1)^popcount(r & c) / √n
    x = np.random.default_rng(1).standard_normal((3, 48)).astype(np.float32)
    ref = np.concatenate([x[:, i * 16:(i + 1) * 16] @ H for i in range(3)], axis=1)
    assert np.abs(fwht(x, 16) - ref).max() < 1e-5
    with pytest.raises(ValueError):
        fwht(x, 20)


def test_round_trip_signs_and_gdn_permutation():
    h, rng = _h()
    p = gdn_tiled_order(96, 12, 4)
    assert sorted(p.tolist()) == list(range(96)) and p[:10].tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 32, 33]   # hd 8, nk 4, rep 3
    assert gdn_tiled_order(96, 4, 4) is None                                                  # rep 1: 並べ替えなし
    for name in ("blk.0.ssm_out.weight", "blk.0.ffn_down.weight"):
        W = rng.standard_normal((5, 96)).astype(np.float32)
        Wf = h.to_stored(name, W)
        assert np.abs(h.to_true(name, Wf) - W).max() < 1e-5
        x = rng.standard_normal((7, 96)).astype(np.float32)
        # グラフは畳んだ重みに H·D·P·x を食べさせる: W_f · x_mm = W · x
        assert np.abs(h.act_to_folded(name, x) @ Wf.T - x @ W.T).max() < 1e-4
    e = rng.standard_normal((3, 96)).astype(np.float32)
    assert np.abs(h.embed_true(h.embed_stored(e)) - e).max() < 1e-5


def test_projection_of_a_rotated_matrix_equals_the_true_one():
    """回した行列のまま作った射影の変化 ΔW_f = B · to_stored(A) は、元の向きの ΔW = B · A を回したものと同じ。行列積も一致。"""
    h, rng = _h(perm=True)
    name = "blk.0.ssm_out.weight"
    W = rng.standard_normal((40, 96)).astype(np.float32)
    r = rng.standard_normal(40)
    r /= np.linalg.norm(r)
    cols = np.arange(8, 16)                                       # 1 つのヘッド(8 列)
    A = np.zeros((1, 96), np.float32)
    A[0, cols] = r @ W[:, cols]
    B = (-2.0 * r)[:, None].astype(np.float32)                    # s = 2
    dW = B @ A
    dWf = B @ h.to_stored(name, A)
    assert np.abs(h.to_stored(name, dW) - dWf).max() < 1e-5
    x = rng.standard_normal((5, 96)).astype(np.float32)
    lhs = h.act_to_folded(name, x) @ (h.to_stored(name, W) + dWf).T
    assert np.abs(lhs - x @ (W + dW).T).max() < 1e-3
    head_write = x[:, cols] @ W[:, cols].T
    after = head_write + x @ dW.T
    assert np.allclose(after @ r, -(head_write @ r), atol=1e-4)  # s=2: そのヘッドの r の成分が反転
    assert np.count_nonzero(np.abs(dWf).max(axis=0) > 1e-7) > len(cols)   # 回した向きでは区切り全体に広がる


def _ternary_q2_0(rows, cols, rng):
    """3 値(コード 0・1・2)と 64 個ごとの倍率の Q2_0 のバイト列。"""
    nb = cols // 64
    d = (np.abs(rng.standard_normal((rows, nb))) * 0.02 + 0.01).astype(np.float16)
    q = rng.integers(0, 3, size=(rows, cols))
    raw = np.zeros((rows, nb, 18), np.uint8)
    raw[:, :, :2] = d.reshape(rows, nb, 1).view(np.uint8).reshape(rows, nb, 2)
    return encode(raw.reshape(rows, -1), "Q2_0", rows, cols, q), q


def test_ternary_rounding_keeps_the_edit_and_touches_only_target_columns():
    rng = np.random.default_rng(3)
    rows, cols = 256, 512
    raw, q0 = _ternary_q2_0(rows, cols, rng)
    q, sc, W = decode(raw, "Q2_0", rows, cols)
    assert (q == q0).all() and set(np.unique(q).tolist()) <= {0, 1, 2}
    r = rng.standard_normal(rows)
    r /= np.linalg.norm(r)
    cs = np.arange(64, 192)                                       # 2 ブロック分の列(回した向きの区切りの一部)
    T = -np.outer(r, r @ W[:, cs])                                # 列ごとの目標(span(r) の中)
    qn, D = solve_columns(q[:, cs], sc[:, cs], "Q2_0", r[:, None], T)
    kept = float(np.sum(T * D) / np.sum(T * T))
    Qb = basis(r[:, None])
    off = D - Qb @ (Qb.T @ D)
    assert kept > 0.9 and np.linalg.norm(off) / np.linalg.norm(T) < 3.0
    qq = q.copy()
    qq[:, cs] = qn
    new = encode(raw, "Q2_0", rows, cols, qq)
    q2, sc2, W2 = decode(new, "Q2_0", rows, cols)
    assert np.array_equal(sc2, sc)                                # 倍率はそのまま
    keep = np.setdiff1d(np.arange(cols), cs)
    assert np.array_equal(q2[:, keep], q[:, keep])                # ほかの列のコードはそのまま
    assert np.allclose(W2[:, cs] - W[:, cs], D, atol=1e-6)


def test_fields_from_gguf_metadata():
    vals = {"prism.hadamard.version": 1, "prism.hadamard.block_size": 1024, "prism.hadamard.sign_mode": "explicit",
            "prism.hadamard.sign_widths": [1024, 2048], "prism.hadamard.sign_values": [1] * 1024 + [-1] * 2048,
            "prism.hadamard.weight_names": ["output.weight", "blk.0.ssm_out.weight"], "prism.hadamard.inverse_weight_names":
            ["token_embd.weight"], "prism.hadamard.gdn_v_grouped": True, "x.ssm.time_step_rank": 48, "x.ssm.group_count": 16}
    h = Hadamard.from_fields(lambda k, d=None: vals.get(k, d), "x")
    assert h.block == 1024 and h.signs[2048][0] == -1 and h.is_folded("output.weight") and h.gdn == (48, 16)
    assert Hadamard.from_fields(lambda k, d=None: None, "x") is None


# --- 実モデル ------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not MODEL or not Path(MODEL).exists(), reason="GNE_TEST_BONSAI25 に Ternary-Bonsai 2.5 の GGUF が要ります")
def test_real_rotation_and_projection(tmp_path):
    from gne.api import Session
    from gne.attn import _names, _probe, head_out_names, writer_out_name
    from gne.weights import _raw_f32
    s = Session(MODEL, root=tmp_path / "root", n_ctx=1024, n_seq_max=2)
    try:
        w, e = s.weights, s.engine
        assert w.hadamard is not None and w.hadamard.block == 1024 and w.n_main == 64
        rng = np.random.default_rng(7)
        Ls = list(range(w.meta.n_layer))
        vec = {L: rng.standard_normal(w.meta.n_embd).astype(np.float32) for L in Ls}
        dd = s.store.direction_dir(w.meta.model_id)
        dd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / "rnd.npz", layers=np.array(Ls, np.int32), **{f"layer_{L}": v for L, v in vec.items()},
                 **{f"scale_{L}": np.ones(w.meta.n_embd, np.float32) for L in Ls}, method="mean_diff", positions="last",
                 contrast_sha="x", source="test", n_rows_A=1, n_rows_B=1)
        ids = e.tokenize_prompt(e.render_chat([{"role": "user", "content": "Tell me about the sea."}]))
        cap, ctx = _probe(e, need=len(ids))
        names = _names(e, cap, ctx, ids)
        for L, h in ((11, 5), (10, 7)):                         # 全注意のヘッドと線形注意のヘッド
            li = w.arch.layers[L]
            an, on = head_out_names(s, names, [L])[L], writer_out_name(s, names, L)
            cap.set_wanted(lambda nm, want={an, on}: nm in want)

            def run(lora):
                e.set_lora(ctx, lora)
                e.clear_memory(ctx)
                e.set_cvec(ctx, None)
                e.prefill(ctx, [ids])
                got = cap.take()
                e.set_lora(ctx, None)
                return got
            base = run(None)
            a = base[an].astype(np.float64).reshape(len(ids), -1)
            o = base[on].astype(np.float64)
            Wt = w.head_writer_matrix(L)
            rel = np.median(np.linalg.norm(a @ Wt.T - o, axis=1) / np.linalg.norm(o, axis=1))
            raw = _raw_f32(w.tensor(f"blk.{L}.{li.head_writer}.weight"))
            rel_raw = np.median(np.linalg.norm(a @ raw.T - o, axis=1) / np.linalg.norm(o, axis=1))
            assert rel < 0.02 and rel_raw > 0.5, (rel, rel_raw)  # 元の向きの重みで出力を計算し直せる(保存のままでは合わない)
            lo, hi = h * li.head_dim, (h + 1) * li.head_dim
            r = vec[L] / np.linalg.norm(vec[L])
            c = (a[:, lo:hi] @ Wt[:, lo:hi].T) @ r
            for sv in (1.0, 2.0):
                got = run(s.lora_for(s.recipe(units=[f"{L}:H{h}:s{sv:g}@rnd"])))
                dl = got[on].astype(np.float64) - o
                big = np.abs(c) > 0.05 * np.abs(c).max()
                assert np.allclose((c + dl @ r)[big] / c[big], 1.0 - sv, atol=1e-3)
                perp = dl - np.outer(dl @ r, r)
                assert np.linalg.norm(perp) < 1e-4 * np.linalg.norm(a[:, lo:hi] @ Wt[:, lo:hi].T)
        from gne.hadamard_bake import plan_tensor                # 元の大きさのままの書き込み(書かずに数だけ)
        from gne.headproj import ProjBuilder, proj_heads
        rec = s.recipe(units=["11:H5:s1@rnd"])
        tens = ProjBuilder(w, s.direction_set).tensors(proj_heads(rec))
        (name, (A, B)), = tens.items()
        p = plan_tensor(w, name, A, B, compare=False)
        assert p["columns_touched"] == 1024 and p["codes_changed"] > 0 and np.isfinite(p["edit_kept"])
    finally:
        s.close()


def test_other_bakes_stop_on_rotated_weights():
    """重みを回した向きで持つモデルでは、gain・ablate・鍵つきの書き込みの焼き込みは、書く前に止まる(回した向きに直さずに書くと、
    読み込めて応答も出る、違う重みになる)。LoRA は止めない。ふつうのモデルでは何もしない。"""
    from types import SimpleNamespace
    import pytest
    from gne.api import Session
    from gne.steer import GneError
    rot = SimpleNamespace(weights=SimpleNamespace(hadamard=object()))
    plain = SimpleNamespace(weights=SimpleNamespace(hadamard=None))
    with pytest.raises(GneError, match="prism.hadamard"):
        Session._no_rotated_bake(rot, "gain の焼き込み")
    assert Session._no_rotated_bake(plain, "gain の焼き込み") is None
    import inspect
    for fn in (Session.gain, Session.ablate):                       # 入口が、焼き込みのときに確かめを呼んでいる
        assert "_no_rotated_bake" in inspect.getsource(fn)

