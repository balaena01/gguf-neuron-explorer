"""FiSH+: 指示(system プロンプト)つきの返事を、指示なしで出るように、MLP のニューロンへ学習なしで書く。docs/fish-plus.md。

FiSH(gne/nwrite.py)は、場面の鍵が開いた位置で、決まった 1 本の方向を書く。FiSH+ は、書くベクトルをその位置の MLP の入力 x から
線形の写像で作る(位置ごとに違うベクトルを書く)。作り方は次の 4 段で、どれも最小二乗(リッジ回帰)と特異値分解だけ。

1. 教える材料: 指示つきのモデル自身の返事を、指示あり・指示なしの両方で読ませる(同じ返事のトークンを与える)。返事の各位置で、
   鍵 x = 指示なしで読んだときの層 L の MLP の入力(正規化の後)、値 v = 層 L の出口の残差の差(指示あり − 指示なし)。
   値を持たせるのは「決め手の位置」だけ(指示で、教える返事のトークンの確率が rise 以上上がるか、いちばん確からしいトークンが変わる
   位置)。ほかの位置の値は 0。書き込みたくない場面(dont_touch)の返事と、質問を読んでいる位置は、背景の行にする。
2. 場面の鍵 w_s と、どの位置でもほぼ 1 を返す鍵 w_o: x から 1(教える返事の位置)/ 0(背景)と、1(全部)へのリッジ回帰
   (切片なし、2 つの群の重みは半分ずつ)。
3. 写像 W: 教える返事の行だけで、x から v へのリッジ回帰。特異値分解で階数 r に切る(W ≈ Σ b_i a_iᵀ)。
4. 成分 1 つにニューロン 2 個(上限つきの形): ゲートの行 = S(w_s − a·w_o)・S(w_s − b·w_o)、入力の行 = c_i·a_i、
   出力の列 = ± α·b_i ÷ (c_i·S·(b − a))。足す量 = [silu(S(s − a·o)) − silu(S(s − b·o))] ÷ (S(b − a)) × (a_iᵀx) × α·b_i
   (s = w_sᵀx、o = w_oᵀx。c_i は入力の行の出力の大きさをそろえる倍率 = 1 ÷ 教える行での a_iᵀx の二乗平均の平方根)。

レシピのユニットは L:map:nw:aα@NAME(!rR で階数)。当て方は FiSH と同じ実行時の LoRA(ffn_gate・ffn_up・ffn_down の差し替え)。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import keyed as K
from .nwrite import CAP_DEFAULT, S_CAP, check_mlp, mlp_in_name, silu
from .steer import GneError

RISE_DEFAULT, TOP_P_DEFAULT = 0.2, 0.3            # 決め手の位置: 確率の上がり方 / いちばん確からしいトークンが変わったときの、その確率の下限
KEEP_REST_DEFAULT, FIRST_WEIGHT_DEFAULT = 0.30, 3.0  # 決め手でない教える位置を残す割合(値 0 の行)/ 返事ごとの最初の決め手の位置の重み
KEY_RIDGE_DEFAULT, MAP_RIDGE_DEFAULT = 0.1, 0.3   # 鍵・写像のリッジの強さ(グラム行列の対角の平均に対する比)
RANK_DEFAULT = 256
RANKS_SHOWN = (4, 8, 16, 32, 64, 128, 256, 512)
_NAME_RE = re.compile(r"[\w.][\w.\-]*")


# --- 写像のファイル ----------------------------------------------------------------------------------------------

@dataclass
class MapSet:
    """FiSH+ の写像(<root>/keys/<model_id>/maps/<名前>.npz)。層ごとに w_scene・w_one(長さ n_embd)、A(r × n_embd、入力の側)、
    B(n_embd × r、出力の側。特異値を掛けてある)、rms(長さ r)、neurons(上書きするニューロン 2r 個。成分 i が 2i・2i+1 番目)。"""
    name: str
    model_id: str
    a: float
    b: float
    s: float
    layers: dict[int, dict] = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def rank(self, L: int) -> int:
        return int(self.layers[int(L)]["A"].shape[0])

    def layer(self, L: int) -> dict:
        if int(L) not in self.layers:
            raise GneError("BAD_RECIPE", f"写像 {self.name} に層 {L} がありません({sorted(self.layers)})")
        return self.layers[int(L)]

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {"meta": np.array(json.dumps({"name": self.name, "model_id": self.model_id, "a": self.a, "b": self.b, "s": self.s,
                                             "layers": sorted(self.layers), "info": self.info}, ensure_ascii=False))}
        for L, d in self.layers.items():
            for k in ("w_scene", "w_one", "A", "B", "rms"):
                arrs[f"L{L}.{k}"] = np.asarray(d[k], dtype=np.float32)
            arrs[f"L{L}.neurons"] = np.asarray(d["neurons"], dtype=np.int64)
        tmp = path.with_suffix(".part.npz")
        np.savez(tmp, **arrs)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "MapSet":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            layers = {int(L): {**{k: z[f"L{L}.{k}"].astype(np.float64) for k in ("w_scene", "w_one", "A", "B", "rms")},
                               "neurons": [int(j) for j in z[f"L{L}.neurons"]]} for L in meta["layers"]}
        return cls(name=meta["name"], model_id=meta["model_id"], a=float(meta["a"]), b=float(meta["b"]), s=float(meta["s"]),
                   layers=layers, info=meta.get("info") or {})


def map_dir(session) -> Path:
    return K.key_dir(session) / "maps"


def map_path(session, name: str) -> Path:
    if not _NAME_RE.fullmatch(str(name)):
        raise GneError("BAD_ARGS", f"写像の名前 {name!r} が不正です(英数字・_・.・- だけ)")
    return map_dir(session) / f"{name}.npz"


def load_map(session, name: str) -> MapSet:
    """名前 → MapSet(Session の中で、ファイルの更新時刻と大きさが同じ間は使い回す)。"""
    p = map_path(session, name)
    if not p.exists():
        raise GneError("NO_SUCH_MAP", f"写像 {name} がありません({p})", "gne nw map --contrast … --layers … --name NAME で作ります")
    st = p.stat()
    cache = session.__dict__.setdefault("_nw_maps", {})
    hit = cache.get(name)
    if hit is None or hit[0] != (st.st_mtime_ns, st.st_size):
        hit = cache[name] = ((st.st_mtime_ns, st.st_size), MapSet.load(p))
    return hit[1]


def list_maps(session) -> list[dict]:
    out = []
    d = map_dir(session)
    for p in sorted(d.glob("*.npz")) if d.exists() else []:
        if p.name.endswith(".part.npz"):
            continue
        try:
            m = MapSet.load(p)
        except Exception as e:      # noqa: BLE001 - 壊れたファイルは一覧に理由つきで出す
            out.append({"name": p.stem, "error": str(e)})
            continue
        out.append({"name": m.name, "layers": [{"layer": L, "rank": m.rank(L), "neurons": len(m.layers[L]["neurons"])} for L in sorted(m.layers)],
                    "contrast": m.info.get("contrast"), "a": m.a, "b": m.b, "s": m.s, "path": str(p)})
    return out


# --- 式 -------------------------------------------------------------------------------------------------------

def gate_amount(x: np.ndarray, w_scene: np.ndarray, w_one: np.ndarray, a: float, b: float, s: float):
    """行 x(位置 × n_embd)→(ゲートの開き 0〜ほぼ 1、場面の鍵の出力、ほぼ 1 を返す鍵の出力)。"""
    sc, on = x @ w_scene, x @ w_one
    return (silu(s * (sc - a * on)) - silu(s * (sc - b * on))) / (s * (b - a)), sc, on


def map_parts(m: MapSet, L: int, rank: int | None, alpha: float, kk: float = 1.0) -> list[tuple]:
    """写像 → 差し替えるニューロンごとの (番号, ゲートの行, 入力の行, 出力の列, 量の換算)。nwrite.nw_tensors がそのまま LoRA にする。
    kk(量子化の丸めへの対処。nwrite の kscale と同じ)は、入力の行を 1/kk、出力の列を kk 倍にする(足す量は同じで、活性が 1/kk)。"""
    d = m.layer(L)
    r = m.rank(L) if rank is None else int(rank)
    if not 1 <= r <= m.rank(L):
        raise GneError("BAD_RECIPE", f"写像 {m.name} の層 {L} の階数は 1〜{m.rank(L)} です({r})")
    g = 1.0 / (m.s * (m.b - m.a))
    ga, gb = m.s * (d["w_scene"] - m.a * d["w_one"]), m.s * (d["w_scene"] - m.b * d["w_one"])
    parts = []
    for i in range(r):
        c = 1.0 / max(float(d["rms"][i]), 1e-9)
        up, down = d["A"][i] * c / kk, d["B"][:, i] / c * g * float(alpha) * kk
        parts.append((int(d["neurons"][2 * i]), ga, up, down, g * kk))
        parts.append((int(d["neurons"][2 * i + 1]), gb, up, -down, -g * kk))
    return parts


def plan_row(weights, u, m: MapSet, stats_of=None) -> dict:
    """レシピのユニット(kind map)→ nwrite.nw_plan の行と同じ形の行。ユニットの kscale(数か auto)で、活性を小さくできる
    (auto は nwrite.kscale_of と同じ決め方: 開いたときの活性の目安 ÷ (16 × 中立の文でのブロックごとの活性の最大の中央値))。"""
    from .nwrite import kscale_of
    L = int(u.layer)
    if m.model_id and m.model_id != weights.meta.model_id:
        raise GneError("BAD_RECIPE", f"写像 {m.name} は別のモデル({m.model_id})で作ったものです")
    d = m.layer(L)
    n_embd, n_ff = weights.meta.n_embd, weights.meta.n_ff_at(L)
    if d["w_scene"].size != n_embd:
        raise GneError("BAD_RECIPE", f"写像 {m.name} の層 {L} の長さ {d['w_scene'].size} が n_embd {n_embd} と違います")
    rank = getattr(u, "rank", None)
    f = {"form": "cap", "s": m.s, "a": m.a, "b": m.b, "kscale": getattr(u, "kscale", None)}
    st = None
    if f["kscale"] == "auto":
        if stats_of is None:
            raise GneError("BAD_ARGS", f"{u.label()}: kscale auto には層の活性の大きさが要ります(Session の道具から使ってください)")
        st = stats_of(L, None)
    kk = kscale_of(f, st, 1.0)
    parts = map_parts(m, L, rank, float(u.k), kk)
    bad = [p[0] for p in parts if not 0 <= p[0] < n_ff]
    if bad:
        raise GneError("BAD_RECIPE", f"写像 {m.name} の層 {L} のニューロン {bad[:4]} は範囲外です(0..{n_ff - 1})")
    r = len(parts) // 2
    sv = np.linalg.norm(d["B"][:, :r], axis=0)
    return {"unit": u, "layer": L, "direction": m.name, "key": None, "key2": None, "form": "map", "s": m.s, "a": m.a, "b": m.b,
            "rank": r, "alpha": float(u.k), "kappa_gate": d["w_scene"], "kappa_up": d["w_one"], "d": np.zeros(n_embd), "parts": parts,
            "norm": float(abs(float(u.k)) * sv.max()), "kscale_used": float(kk), "peak_act": float(silu(m.s * (1.0 - m.a))) / kk,
            **({"kscale": f["kscale"]} if f["kscale"] else {})}


# --- 教える材料の読み取り -----------------------------------------------------------------------------------------

def _spec(session, contrast, prior_max_tokens=None):
    from .keyed_build import _as_spec
    from .prior import ensure_filled
    spec = _as_spec(ensure_filled(session, contrast, max_tokens=prior_max_tokens))
    cs = spec.contrast
    if not (cs.system_a and str(cs.system_a).strip()):
        raise GneError("BAD_CONTRAST", "FiSH+ には、教える返事を作る指示(対照集合の system_a)が要ります",
                       "system_a に指示を書き、user_prompts に質問、dont_touch に書き込みたくない場面の質問の群を入れてください")
    if cs.has_recipes or cs.separate_prompts:
        raise GneError("BAD_CONTRAST", "FiSH+ の対照集合は、同じ質問を system_a あり・なしで読む形だけです(recipe_a / recipe_b、prompts_a / prompts_b は使えません)")
    if not spec.dont_touch:
        raise GneError("BAD_CONTRAST", "FiSH+ には、書き込みたくない場面の質問の群(dont_touch)が要ります",
                       "ふつうの質問・計算や事実の質問に加えて、教える内容に出てくる語そのものについての質問も入れると、漏れにくくなります")
    return spec


class _Reader:
    """層の MLP の入力と出口の残差を、全位置のロジットと一緒に読む。"""

    def __init__(self, session, layers):
        from .capture import Capture
        self.s, self.e = session, session.engine
        self.layers = [int(L) for L in layers]
        self.cap = Capture()
        seen = set(self.e.list_names(self.e.tokenize("Hi", add_special=True, parse_special=False)[:16]))
        self.x_name = {L: mlp_in_name(seen, L) for L in self.layers}
        self.o_name = {L: f"l_out-{L}" for L in self.layers}
        miss = [n for n in self.o_name.values() if n not in seen]
        if miss:
            raise GneError("ARCH_UNSUPPORTED", f"層の出口の残差({', '.join(miss)})が捕捉できません")
        names = set(self.x_name.values()) | set(self.o_name.values())
        self.cap.set_wanted(lambda n: n in names)

    def run(self, ids, lora=None):
        e = self.e
        ctx = e.probe_ctx(self.cap, need=len(ids), logits_all=True)
        e.set_cvec(ctx, None)
        e.set_lora(ctx, lora or None)
        try:
            e.clear_memory(ctx)
            r = e.prefill(ctx, [list(ids)], logits_all=True)
            got = self.cap.take()
        finally:
            e.set_lora(ctx, None)
        return got, r.all_logits[0]


def _probs(lg: np.ndarray, tok: np.ndarray):
    """ロジット(位置 × 語彙)→(tok の確率、いちばん確からしいトークン、その確率)。64 位置ずつ(全部を一度に float にしない)。"""
    pt, am, pm = [], [], []
    for i in range(0, len(tok), 64):
        x = lg[i:i + 64].astype(np.float32)
        x -= x.max(axis=1, keepdims=True)
        p = np.exp(x)
        p /= p.sum(axis=1, keepdims=True)
        t = np.asarray(tok[i:i + 64])
        pt.append(p[np.arange(len(t)), t])
        am.append(p.argmax(axis=1))
        pm.append(p.max(axis=1))
    return np.concatenate(pt), np.concatenate(am), np.concatenate(pm)


def collect(session, spec, *, layers, idx, dt_subset: str | None, max_tokens: int, rise: float, top_p: float,
            thinking: bool | None = None, progress=None, want_bg_top: bool = False) -> dict:
    """質問 idx の教える返事(system_a つきのモデル自身の返事、greedy)と、dont_touch の群(dt_subset の質問)の無介入の返事を作り、
    読む。戻り値: taught = 質問ごとの {q, ids(指示なしの会話 + 返事), pos(返事の各トークンを決める位置), tok(教えるトークン),
    dec(決め手の位置か), x[L]・v[L](返事の位置の鍵・値)、pre[L](質問を読んでいる位置の鍵)}、
    bg = 質問ごとの {group, q, ids, x[L]、top(want_bg_top のとき、無介入のいちばん確からしい次のトークン)}。"""
    from .direction import _subset
    from .evalx import _generate
    from .reverse import _conv, question_text
    e = session.engine
    cs = spec.contrast
    prompts = cs.prompts("B")
    qs = [prompts[i] for i in idx]
    conv_sy = [_conv(cs.system_a, q) for q in qs]
    conv_no = [_conv(cs.system_b, q) for q in qs]
    bgc = []
    if dt_subset is not None:
        for dt in spec.dont_touch:
            di = _subset(len(dt.prompts), dt_subset)
            bgc += [(dt.name, question_text(dt.prompts[i]), c) for i, c in zip(di, dt.convs(di), strict=True)]
    n_all = 2 * len(qs) + 2 * len(bgc)
    done = [0]

    def tick(k=1, msg="read"):
        done[0] += k
        if progress:
            progress(min(done[0], n_all), n_all, msg)

    outs = _generate(session, [(c, int(max_tokens)) for c in conv_sy], None, None, "all", lambda k: tick(k, "reply: taught"), thinking=thinking)
    bouts = _generate(session, [(c, int(max_tokens)) for _, _, c in bgc], None, None, "all", lambda k: tick(k, "reply: dont_touch"),
                      thinking=thinking) if bgc else []
    rd = _Reader(session, layers)
    Ls = rd.layers
    taught, skipped, n_dec, n_pos = [], [], 0, 0
    for q, c_sy, c_no, o in zip(qs, conv_sy, conv_no, outs, strict=True):
        tick(1, "read: taught")
        reply = [int(t) for t in o["token_ids"] if not e.is_eog(t)]
        p_sy = e.tokenize_prompt(e.render_chat(c_sy, enable_thinking=thinking))
        p_no = e.tokenize_prompt(e.render_chat(c_no, enable_thinking=thinking))
        if not reply or len(p_sy) + len(reply) > e.n_ctx:
            skipped.append(question_text(q))
            continue
        n = len(reply)
        g_no, lg_no = rd.run(p_no + reply)
        i_no = np.arange(len(p_no) - 1, len(p_no) - 1 + n)
        tok = np.asarray(reply)
        pn, an, _ = _probs(lg_no[i_no], tok)
        x = {L: g_no[rd.x_name[L]][i_no].astype(np.float32) for L in Ls}
        pre = {L: g_no[rd.x_name[L]][:len(p_no) - 1].astype(np.float32) for L in Ls}
        o_no = {L: g_no[rd.o_name[L]][i_no].astype(np.float32) for L in Ls}
        del g_no, lg_no
        g_sy, lg_sy = rd.run(p_sy + reply)
        i_sy = np.arange(len(p_sy) - 1, len(p_sy) - 1 + n)
        ps, asy, pmax = _probs(lg_sy[i_sy], tok)
        dec = (ps - pn > float(rise)) | ((an != asy) & (pmax > float(top_p)))
        v = {L: g_sy[rd.o_name[L]][i_sy].astype(np.float32) - o_no[L] for L in Ls}
        del g_sy, lg_sy
        for L in Ls:
            v[L][~dec] = 0.0                         # 決め手でない位置は、いまの返事のままでよい: 何も書かない
        n_dec += int(dec.sum())
        n_pos += n
        taught.append({"q": question_text(q), "conv": c_no, "ids": p_no + reply, "pos": i_no, "tok": tok, "dec": dec, "x": x, "v": v,
                       "pre": pre, "reply": o["text"], "p_base": pn, "top_base": an})
    bg = []
    for (gname, qt, c), o in zip(bgc, bouts, strict=True):
        tick(1, "read: dont_touch")
        ids = e.tokenize_prompt(e.render_chat(c, enable_thinking=thinking)) + [int(t) for t in o["token_ids"] if not e.is_eog(t)]
        if len(ids) > e.n_ctx:
            skipped.append(qt)
            continue
        g, lg = rd.run(ids)
        row = {"group": gname, "q": qt, "conv": c, "ids": ids, "x": {L: g[rd.x_name[L]].astype(np.float32) for L in Ls}, "reply": o["text"]}
        if want_bg_top:
            row["top"] = np.concatenate([lg[i:i + 64].argmax(axis=1) for i in range(0, len(ids), 64)])
        bg.append(row)
        del g, lg
    if not taught:
        raise GneError("BAD_CONTRAST", "教える返事が 1 つも読めませんでした(返事が空か、n_ctx に入りません)")
    return {"taught": taught, "bg": bg, "skipped": skipped, "decisive": n_dec, "positions": n_pos, "reader": rd}


# --- 計算 -----------------------------------------------------------------------------------------------------

def solve_layer(Kt: np.ndarray, Vt: np.ndarray, Wt: np.ndarray, Kb: np.ndarray, *, rank: int, key_ridge: float, map_ridge: float) -> dict:
    """教える行(鍵 Kt・値 Vt・重み Wt)と背景の行 Kb → 場面の鍵・ほぼ 1 を返す鍵・階数 rank に切った写像。"""
    Kt, Vt, Kb = (np.asarray(z, dtype=np.float64) for z in (Kt, Vt, Kb))
    NT, NB, n = len(Kt), len(Kb), Kt.shape[1]
    if NT < 2 or NB < 2:
        raise GneError("BAD_CONTRAST", f"行が足りません(教える行 {NT}、背景の行 {NB})")
    X = np.concatenate([Kt, Kb])
    w8 = np.concatenate([np.full(NT, 0.5 / NT), np.full(NB, 0.5 / NB)])
    G = (X * w8[:, None]).T @ X
    R = G + float(key_ridge) * np.trace(G) / n * np.eye(n)
    w_scene = np.linalg.solve(R, (X * w8[:, None]).T @ np.concatenate([np.ones(NT), np.zeros(NB)]))
    w_one = np.linalg.solve(R, (X * w8[:, None]).T @ np.ones(NT + NB))
    sw = np.sqrt(np.asarray(Wt, dtype=np.float64))[:, None]
    A, Y = Kt * sw, Vt * sw
    if NT <= n:                                    # 行のほうが少なければ、行どうしの内積の行列(NT × NT)で解く(同じ解)
        Kd = A @ A.T
        lam = float(map_ridge) * np.trace(Kd) / NT
        W = (A.T @ np.linalg.solve(Kd + lam * np.eye(NT), Y)).T
    else:
        C = A.T @ A
        lam = float(map_ridge) * np.trace(C) / NT
        W = np.linalg.solve(C + lam * np.eye(n), A.T @ Y).T
    U, sv, Vh = np.linalg.svd(W, full_matrices=False)
    r = int(min(rank, int((sv > sv[0] * 1e-9).sum())))
    Am, Bm = Vh[:r], U[:, :r] * sv[:r]
    rms = np.sqrt(((Kt @ Am.T) ** 2).mean(axis=0))
    return {"w_scene": w_scene, "w_one": w_one, "A": Am, "B": Bm, "rms": rms, "sv": sv[:r]}


def _rows(taught: list[dict], bg: list[dict], L: int, *, keep_rest: float, first_weight: float, rng) -> tuple:
    """(教える行の鍵・値・重み、背景の行の鍵)。決め手でない教える位置は keep_rest の割合だけ残す(値 0 の行)。"""
    Kt, Vt, Wt, Kb = [], [], [], []
    for t in taught:
        dec = t["dec"]
        m = dec | (rng.random(len(dec)) < float(keep_rest))
        w = np.ones(len(dec))
        if dec.any():
            w[int(np.argmax(dec))] = float(first_weight)
        Kt.append(t["x"][L][m])
        Vt.append(t["v"][L][m])
        Wt.append(w[m])
        Kb.append(t["pre"][L])
    Kb += [b["x"][L] for b in bg]
    return np.concatenate(Kt), np.concatenate(Vt), np.concatenate(Wt), np.concatenate(Kb)


def predict_stats(sol: dict, taught: list[dict], bg: list[dict], L: int, a: float, b: float, s: float) -> dict:
    """読んだ行だけからの見込み(当てて測った値ではない): ゲートの開き方と、階数ごとの「書くベクトルと教える値の向きの一致」・
    背景に書く大きさ(決め手の位置の値の大きさの平均に対する比)。"""
    cat = lambda xs: np.concatenate(xs).astype(np.float64) if xs else np.zeros((0, sol["w_scene"].size))
    Xd = cat([t["x"][L][t["dec"]] for t in taught])
    Vd = cat([t["v"][L][t["dec"]] for t in taught])
    Xr = cat([t["x"][L][~t["dec"]] for t in taught])
    Xb = cat([t["pre"][L] for t in taught] + [x["x"][L] for x in bg])
    gd = gate_amount(Xd, sol["w_scene"], sol["w_one"], a, b, s)[0] if len(Xd) else np.zeros(0)
    gr = gate_amount(Xr, sol["w_scene"], sol["w_one"], a, b, s)[0] if len(Xr) else np.zeros(0)
    gbk, _, ob = gate_amount(Xb, sol["w_scene"], sol["w_one"], a, b, s) if len(Xb) else (np.zeros(0), None, np.zeros(0))
    vn = float(np.linalg.norm(Vd, axis=1).mean()) if len(Vd) else 0.0
    ranks = []
    rmax = sol["A"].shape[0]
    for r in sorted({x for x in RANKS_SHOWN if x < rmax} | {rmax}):
        A, B = sol["A"][:r], sol["B"][:, :r]
        row = {"rank": r, "units": 2 * r}
        if len(Xd):
            P = (gd[:, None] * (Xd @ A.T)) @ B.T
            row["cos"] = float(np.mean((P * Vd).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Vd, axis=1) + 1e-12)))
            row["size"] = float(np.linalg.norm(P, axis=1).mean() / max(vn, 1e-12))
        if len(Xb) and vn:
            row["background_size"] = float(np.linalg.norm((gbk[:, None] * (Xb @ A.T)) @ B.T, axis=1).mean() / vn)
        if len(Xr) and vn:
            row["rest_size"] = float(np.linalg.norm((gr[:, None] * (Xr @ A.T)) @ B.T, axis=1).mean() / vn)
        ranks.append(row)
    return {"decisive_rows": int(len(Xd)), "background_rows": int(len(Xb)), "value_norm_mean": vn,
            "gate_open_decisive": float((gd > 0.9).mean()) if len(gd) else None,
            "gate_mean_decisive": float(gd.mean()) if len(gd) else None,
            "gate_open_background": float((gbk > 0.5).mean()) if len(gbk) else None,
            "gate_mean_background": float(gbk.mean()) if len(gbk) else None,
            "one_mean": float(ob.mean()) if len(ob) else None, "one_sd": float(ob.std()) if len(ob) else None, "ranks": ranks}


def _pick_neurons(session, layers, need: dict[int, int], neurons, progress=None) -> tuple[dict[int, list[int]], str]:
    """上書きするニューロン。neurons(層 → 番号のリスト)を渡せばそれ、無ければ gne nw neurons と同じ測り方で、働きの小さい順に取る。"""
    if neurons:
        out = {}
        for L in layers:
            js = [int(j) for j in (neurons.get(L) or neurons.get(str(L)) or [])]
            if len(js) < need[L] or len(set(js)) != len(js):
                raise GneError("BAD_ARGS", f"L{L}: ニューロンは重なりなしで {need[L]} 個要ります(階数 × 2。渡された数 {len(js)})")
            out[L] = js[:need[L]]
        return out, "given"
    from .nwrite import neuron_usage
    if progress:
        progress(0, 1, "neurons")
    use = neuron_usage(session, layers, top=max(need.values()))
    out = {}
    for row in use["layers"]:
        L = int(row["layer"])
        out[L] = [int(r["neuron"]) for r in row["rows"]][:need[L]]
    return out, "least_active"


def build_map(session, contrast, *, layers, name: str | None = None, rank: int = RANK_DEFAULT, subset: str = "even",
              max_tokens: int = 64, rise: float = RISE_DEFAULT, top_p: float = TOP_P_DEFAULT, keep_rest: float = KEEP_REST_DEFAULT,
              first_weight: float = FIRST_WEIGHT_DEFAULT, key_ridge: float = KEY_RIDGE_DEFAULT, map_ridge: float = MAP_RIDGE_DEFAULT,
              cap: tuple[float, float] = CAP_DEFAULT, s: float = S_CAP, neurons: dict | None = None, thinking: bool | None = None,
              seed: int = 0, prior_max_tokens: int | None = None, progress=None) -> dict:
    """写像を作って保存する(gne nw map)。layers の層ごとに解き、作成に使っていない質問(subset の反対側)での見込みを表にして返す。
    どの層・どの階数を使うかは、表と gne nw map-check(当てて測る)を見て、レシピのユニットで決める(ここでは選ばない)。"""
    from .direction import _subset
    t0 = time.perf_counter()
    spec = _spec(session, contrast, prior_max_tokens)
    cs = spec.contrast
    w = session.weights
    Ls = sorted({int(L) for L in (layers or [])})
    if not Ls:
        raise GneError("BAD_ARGS", "写像を作る層(layers)を指定してください")
    for L in Ls:
        check_mlp(w, L)
        if L == K.last_main_layer(w):
            raise GneError("BAD_ARGS", f"層 {L} は最終層です。捕捉の行が間引かれるので使えません", "最終層より前の層を使ってください")
    a, b = float(cap[0]), float(cap[1])
    if not (0 < a < b and float(s) > 0 and int(rank) >= 1):
        raise GneError("BAD_ARGS", "しきい値は 0 < a < b、ゲートの倍率 s は正、階数は 1 以上にしてください")
    if subset not in ("even", "odd", "all"):
        raise GneError("BAD_ARGS", f"subset は even / odd / all です({subset!r})")
    name = name or f"{cs.name}_map"
    path = map_path(session, name)
    n_q = len(cs.prompts("B"))
    fit_idx = _subset(n_q, subset)
    held_idx = [i for i in range(n_q) if i not in set(fit_idx)]
    got = collect(session, spec, layers=Ls, idx=list(fit_idx) + held_idx, dt_subset="all", max_tokens=max_tokens, rise=rise,
                  top_p=top_p, thinking=thinking, progress=progress)
    # collect は読めなかった質問を飛ばすので、質問の文で作成側・確かめ側に分け直す
    from .reverse import question_text
    prompts = cs.prompts("B")
    fit_text = {question_text(prompts[i]) for i in fit_idx}
    t_fit = [t for t in got["taught"] if t["q"] in fit_text]
    t_held = [t for t in got["taught"] if t["q"] not in fit_text]
    bg_fit, bg_held = [], []
    seen: dict[str, int] = {}
    for x in got["bg"]:                                 # dont_touch は群ごとに、偶数番目を作成、奇数番目を確かめに(subset all は全部を作成に)
        k = seen[x["group"]] = seen.get(x["group"], -1) + 1
        (bg_fit if subset == "all" or k % 2 == (0 if subset == "even" else 1) else bg_held).append(x)
    if not t_fit or not any(t["dec"].any() for t in t_fit):
        raise GneError("BAD_CONTRAST", "決め手の位置が 1 つもありません(指示ありとなしで、返事のトークンの確率がほとんど変わりません)",
                       "system_a の指示でモデルの返事が実際に変わるかを確かめてください(rise を下げることもできます)")
    rng = np.random.default_rng(seed)
    sols, table = {}, []
    for k, L in enumerate(Ls):
        Kt, Vt, Wt, Kb = _rows(t_fit, bg_fit, L, keep_rest=keep_rest, first_weight=first_weight, rng=rng)
        sols[L] = solve_layer(Kt, Vt, Wt, Kb, rank=int(rank), key_ridge=key_ridge, map_ridge=map_ridge)
        row = {"layer": L, "rank": int(sols[L]["A"].shape[0]), "taught_rows": int(len(Kt)), "background_rows": int(len(Kb)),
               "fit": predict_stats(sols[L], t_fit, bg_fit, L, a, b, float(s))}
        if t_held:
            row["held_out"] = predict_stats(sols[L], t_held, bg_held, L, a, b, float(s))
        table.append(row)
        if progress:
            progress(k + 1, len(Ls), f"solve: L{L}")
    need = {L: 2 * int(sols[L]["A"].shape[0]) for L in Ls}
    for L in Ls:
        if need[L] > w.meta.n_ff_at(L):
            raise GneError("BAD_ARGS", f"L{L}: 階数 {need[L] // 2} にはニューロンが {need[L]} 個要りますが、層には {w.meta.n_ff_at(L)} 個しかありません")
    js, how = _pick_neurons(session, Ls, need, neurons, progress)
    m = MapSet(name=name, model_id=session.meta.model_id, a=a, b=b, s=float(s),
               layers={L: {**{k: sols[L][k] for k in ("w_scene", "w_one", "A", "B", "rms")}, "neurons": js[L]} for L in Ls},
               info={"contrast": cs.name, "contrast_sha": cs.sha, "subset": subset, "max_tokens": int(max_tokens), "rise": float(rise),
                     "top_p": float(top_p), "keep_rest": float(keep_rest), "first_weight": float(first_weight),
                     "key_ridge": float(key_ridge), "map_ridge": float(map_ridge), "seed": int(seed), "neurons_from": how,
                     "thinking": thinking, "questions_fit": len(t_fit), "questions_held_out": len(t_held),
                     "dont_touch": [dt.name for dt in spec.dont_touch]})
    m.save(path)
    session.__dict__.get("_nw_maps", {}).pop(name, None)
    dec_fit = sum(int(t["dec"].sum()) for t in t_fit)
    pos_fit = sum(len(t["dec"]) for t in t_fit)
    for row in table:
        row["neurons"] = js[row["layer"]][:8]
        row["unit"] = f"{row['layer']}:map:nw:a1@{name}"
    return {"name": name, "path": str(path), "contrast": cs.name, "subset": subset, "questions_fit": len(t_fit),
            "questions_held_out": len(t_held), "background_fit": len(bg_fit), "background_held_out": len(bg_held),
            "decisive": dec_fit, "positions": pos_fit, "skipped": got["skipped"], "layers": table, "neurons_from": how,
            "a": a, "b": b, "s": float(s), "examples": [{"q": t["q"], "reply": t["reply"][:200]} for t in t_fit[:3]],
            "notes": ["held_out は作成に使っていない質問の行での見込みです(当てて測った値ではありません)。層と階数は gne nw map-check で当てて測って決めます",
                      "cos は、決め手の位置で書くベクトルと教える値の向きの一致。background_size は、背景の位置に書く大きさ(決め手の位置の値の大きさを 1 として)"],
            "seconds": time.perf_counter() - t0}


# --- 当てて測る ------------------------------------------------------------------------------------------------

def check_map(session, recipe, contrast, *, subset: str = "odd", max_tokens: int | None = None, replies: int = 4,
              reply_tokens: int = 64, thinking: bool | None = None, prior_max_tokens: int | None = None, progress=None) -> dict:
    """写像のユニットを持つレシピを当てて、作成に使っていない質問(subset)で測る(gne nw map-check)。
    - taught_top1: 決め手の位置で、指示なしのいちばん確からしいトークンが教えるトークンになった割合(base は当てる前)。
    - background_flip: dont_touch の返事の全位置で、いちばん確からしい次のトークンが変わった割合。
    - 層の出口の残差の変化: 決め手の位置での、実際の変化と教える値の向きの一致(cos)と、教える値に合わせるための倍率
      (scale_to_match。実際の変化にこれを掛けると、教える値に最小二乗でいちばん近い)。dont_touch では変化の大きさ
      (決め手の位置の値の大きさの平均を 1 として)。
    - replies: 当てた返事と当てる前の返事を、狙う場面・dont_touch から replies 件ずつ(読んで確かめる)。"""
    from .direction import _subset
    from .evalx import _generate
    t0 = time.perf_counter()
    units = [u for u in recipe.nw_units if u.kind == "map" and u.k]
    if not units:
        raise GneError("BAD_RECIPE", "写像のユニットがありません(例 --unit 12:map:nw:a1@NAME)")
    spec = _spec(session, contrast, prior_max_tokens)
    cs = spec.contrast
    maps = {u.direction: load_map(session, u.direction) for u in units}
    info = next(iter(maps.values())).info
    mt = int(max_tokens or info.get("max_tokens") or 64)
    Ls = sorted({int(u.layer) for u in units})
    Lt = max(Ls)
    lora = [(str(session.nw_lora(recipe)), 1.0)]
    idx = _subset(len(cs.prompts("B")), subset)
    got = collect(session, spec, layers=[Lt], idx=idx, dt_subset=subset, max_tokens=mt, rise=float(info.get("rise", RISE_DEFAULT)),
                  top_p=float(info.get("top_p", TOP_P_DEFAULT)), thinking=thinking, progress=progress, want_bg_top=True)
    rd = got["reader"]
    hit = base_hit = tot = 0
    num = den = 0.0
    coss, vns, per_q = [], [], []
    for t in got["taught"]:
        dec = t["dec"]
        if not dec.any():
            per_q.append({"q": t["q"], "decisive": 0})
            continue
        g0, _ = rd.run(t["ids"])
        o0 = g0[rd.o_name[Lt]][t["pos"]][dec].astype(np.float64)
        del g0
        g1, lg1 = rd.run(t["ids"], lora)
        real = g1[rd.o_name[Lt]][t["pos"]][dec].astype(np.float64) - o0
        top1 = np.concatenate([lg1[i:i + 64].argmax(axis=1) for i in range(0, len(t["ids"]), 64)])[t["pos"]][dec]
        del g1, lg1
        want = t["v"][Lt][dec].astype(np.float64)
        h, bh, n = int((top1 == t["tok"][dec]).sum()), int((t["top_base"][dec] == t["tok"][dec]).sum()), int(dec.sum())
        hit, base_hit, tot = hit + h, base_hit + bh, tot + n
        num += float((real * want).sum())
        den += float((real * real).sum())
        coss += list((real * want).sum(1) / (np.linalg.norm(real, axis=1) * np.linalg.norm(want, axis=1) + 1e-12))
        vns += list(np.linalg.norm(want, axis=1))
        per_q.append({"q": t["q"], "decisive": n, "taught_top1": h, "taught_top1_base": bh})
    vn = float(np.mean(vns)) if vns else 0.0
    flip = nb = 0
    groups: dict[str, dict] = {}
    for x in got["bg"]:
        g0, _ = rd.run(x["ids"])
        o0 = g0[rd.o_name[Lt]].astype(np.float64)
        del g0
        g1, lg1 = rd.run(x["ids"], lora)
        top1 = np.concatenate([lg1[i:i + 64].argmax(axis=1) for i in range(0, len(x["ids"]), 64)])
        ch = np.linalg.norm(g1[rd.o_name[Lt]].astype(np.float64) - o0, axis=1)
        del g1, lg1
        f = int((top1 != x["top"]).sum())
        flip, nb = flip + f, nb + len(top1)
        gr = groups.setdefault(x["group"], {"questions": 0, "positions": 0, "flip": 0, "change": []})
        gr["questions"] += 1
        gr["positions"] += len(top1)
        gr["flip"] += f
        gr["change"].append(float(ch.mean() / max(vn, 1e-12)) if vn else None)
    for gr in groups.values():
        ch = [c for c in gr.pop("change") if c is not None]
        gr["change_size"] = float(np.mean(ch)) if ch else None
        gr["flip_share"] = gr["flip"] / max(gr["positions"], 1)
    out_replies = []
    k = max(0, int(replies))
    if k:
        sc = [(t["q"], t["conv"], "scene", t["reply"]) for t in got["taught"][:k]]
        seen: dict[str, int] = {}
        dt = []
        for x in got["bg"]:
            seen[x["group"]] = seen.get(x["group"], 0) + 1
            if seen[x["group"]] <= max(1, k // max(len(spec.dont_touch), 1)):
                dt.append((x["q"], x["conv"], f"dont_touch:{x['group']}", x["reply"]))
        items = sc + dt
        gen = _generate(session, [(c, int(reply_tokens)) for _, c, _, _ in items], None, lora, "all", lambda n: None, thinking=thinking)
        base = _generate(session, [(c, int(reply_tokens)) for _, c, _, _ in sc], None, None, "all", lambda n: None, thinking=thinking)
        for i, ((q, _, grp, ref), o) in enumerate(zip(items, gen, strict=True)):
            out_replies.append({"group": grp, "q": q, "reply": o["text"], "base": base[i]["text"] if i < len(sc) else ref,
                                **({"taught": ref} if i < len(sc) else {"same_start": o["text"][:40] == ref[:40]})})
    c = num / den if den > 0 else None
    return {"contrast": cs.name, "subset": subset, "units": [u.label() for u in units], "measured_layer": Lt,
            "questions": len(got["taught"]), "decisive": tot, "positions": got["positions"], "skipped": got["skipped"],
            "taught_top1": hit / tot if tot else None, "taught_top1_base": base_hit / tot if tot else None,
            "background_positions": nb, "background_flip": flip / nb if nb else None, "groups": groups,
            "cos": float(np.mean(coss)) if coss else None, "scale_to_match": c, "value_norm_mean": vn,
            "by_question": per_q, "replies": out_replies,
            "notes": ["scale_to_match が 1 から離れているときは、ユニットの α にこの値を掛けると、書く大きさが教える値に近づきます(掛けるかどうかは、"
                      "taught_top1 と background_flip と返事を見て決めます)"],
            "seconds": time.perf_counter() - t0}
