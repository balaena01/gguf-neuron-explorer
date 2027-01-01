"""UI のライブ機能(別冊 U2): 3 列チャットの逐次生成、fires、reads you、レシピ、cvec の書き出し、ジョブ。
CHANGE-04 G: HEAD パネルの注目のパターン(attention)と、fires の文章でのヘッドの注目(fires_heads)。
CHANGE-07 G: レシピの keyed のユニット(鍵と α)。keyed は cvec に入らない(書き出しは headproj_export のジョブ)。

GPU を使う処理は GpuArbiter を通す。ジョブ(sweep・lens など)はユニットの切れ目で GPU を譲るので、
チャットや fires はジョブの実行中でも数秒以内に始まる(§8.1)。
"""

from __future__ import annotations

import codecs
import json
import queue
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..jobs import GpuArbiter, JobRunner, standard_kinds
from ..steer import GneError

FIRES_KEEP = 4             # 覚えておく fires の文章の数
FIRES_TOKEN_KEEP = 8       # 文章ごとに覚えておくトークンの全層フィールドの数


class _Stopped(Exception):
    pass


class Live:
    def __init__(self, session, data):
        self.s = session
        self.data = data
        self.arbiter = GpuArbiter()
        self.jobs = JobRunner(session, self.arbiter, standard_kinds())
        self._fires: OrderedDict[str, dict] = OrderedDict()
        self._streams: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self.closing = threading.Event()          # サーバを止めるとき(serve の Ctrl+C)に立つ。配信と生成はこれで止める

    # --- 共通 -------------------------------------------------------------------------------------------
    def _gpu(self, fn):
        """対話的な GPU の処理。ジョブが走っていれば、その切れ目まで待ってから先に通る。警告も集める。"""
        with self.arbiter.interactive():
            self.s.warnings = []
            out = fn()
            return out, list(self.s.warnings)

    def recipe(self, units: list[str], name: str | None = None, ablate: str | dict | None = None,
               proj_correction: str | None = None, proj_lora: str | None = None,
               proj_lora_scale: float | None = None):
        """proj_correction は画面のレシピの「射影の補正」(postnorm / none / unrecorded = 記録の無い古いレシピ、v0.9.0)。"""
        if not units and not ablate and not proj_lora:
            return None
        return self.s.recipe(units=list(units) or None, dose_unit="rel", name=name, ablate=ablate,
                             proj_correction=proj_correction, proj_lora=proj_lora, proj_lora_scale=proj_lora_scale)

    # --- 3 列チャット(§5.3)。SSE の行を順に返す ---------------------------------------------------------
    def steer_stream(self, body: dict):
        """body: {columns: [{label, units: ["14:8949:+1"], ablate?, messages: [...], when?}], max_tokens, system, when}。
        ablate は {direction, scale, layers, from_layer} か "NAME@層:倍率"(§6.17)。
        sampling: {seed?, temperature?, top_k?, top_p?, min_p?, presence_penalty?} ならサンプリング
        (足りない値は SAMPLING_PRESETS["common"]、seed が無ければ乱数)。
        どの列も同じ seed で引くので、列の違いは介入の違いだけになる。
        列ごとに会話の履歴(最後がユーザーの発話)を受け取り、1 列ずつ逐次生成する。状態はクライアントが持つ。
        when は足す位置(§6.15)。列ごとに指定が無ければ全体の when、それも無ければ all。"""
        cols = body.get("columns") or []
        if not cols or len(cols) > 6:
            raise GneError("BAD_ARGS", "columns は 1〜6 列です")
        max_tokens = int(body.get("max_tokens", 128))
        if not 1 <= max_tokens <= 2048:
            raise GneError("BAD_ARGS", "max_tokens は 1〜2048 です")
        recipes = [self.recipe(c.get("units") or [], ablate=c.get("ablate"), proj_correction=c.get("proj_correction"),
                               proj_lora=c.get("proj_lora"), proj_lora_scale=c.get("proj_lora_scale"))
                   for c in cols]                                                   # 形式の誤りは始める前に返す
        from ..when import generate_when, parse_when
        whens = [parse_when(c.get("when") or body.get("when") or "all") for c in cols]
        sampling = None
        if body.get("sampling"):
            from ..engine import Sampling
            from ..steer import SAMPLING_PRESETS, sampling_values
            if not isinstance(body["sampling"], dict):
                raise GneError("BAD_ARGS", "sampling は {seed, temperature, top_k, top_p, min_p, presence_penalty} の表です")
            vals = sampling_values(body["sampling"], base=SAMPLING_PRESETS["common"])
            seed = vals.pop("seed", None)
            sampling = Sampling(**vals, seed=seed if seed is not None else int.from_bytes(uuid.uuid4().bytes[:4], "little"))
        system = body.get("system")
        from ..chat import effort_value                  # チャットテンプレートに渡す思考の量(reasoning_effort。無ければ既定)
        from ..think import template_thinks
        ink = getattr(getattr(self.s, "weights", None), "inkling", None) is not None
        think_on, think_eff = False, None
        if not ink and template_thinks(self.s.engine.chat_template):   # <think> の形のモデル: thinking を省くとモデルの既定
            think_on, think_eff = self.s.think_mode(body.get("thinking"), body.get("reasoning_effort"))
            effort = None
        else:
            effort = effort_value(self.s.engine.chat_template, body.get("reasoning_effort"))
        from ..media import http_content                 # 音声の部品(base64)。ローカルのファイルは読ませない
        hist = [[{**m, "content": http_content(m.get("content")) if m.get("role") == "user" else m.get("content")}
                 for m in (c.get("messages") or [])] for c in cols]
        if ink or template_thinks(self.s.engine.chat_template):
            from ..inkling import answer_part              # Inkling 2・<think> の形: 前の返事の思考の欄は履歴に入れない(回答だけ)
            hist = [[{**m, "content": answer_part(m["content"])} if m.get("role") == "assistant" and isinstance(m.get("content"), str)
                     else m for m in h] for h in hist]
        sid = uuid.uuid4().hex[:8]
        stop = threading.Event()
        self._streams[sid] = stop
        q: queue.Queue = queue.Queue()

        def work():
            t0 = time.perf_counter()
            try:
                with self.arbiter.interactive():
                    q.put({"type": "gpu", "waited_s": time.perf_counter() - t0})
                    self.s.warnings = []
                    for i, (c, r, w) in enumerate(zip(cols, recipes, whens, strict=True)):
                        if stop.is_set():
                            break
                        # CHANGE-05: 専門家全体の gain・route は作業用コピーで読み直して生成する(抜けると元に戻す)
                        with self.s.patched(self.s.patches_for(r)) as e, e.with_template_vars(reasoning_effort=effort), \
                                e.thinking(think_on if not ink else None, think_eff):
                            ctx = e.steer_ctx()
                            msgs = ([{"role": "system", "content": system}] if system else []) + hist[i]
                            ids = e.chat_ids(msgs)
                            if len(ids) + max_tokens > e.n_ctx:
                                raise GneError("CONTEXT_FULL", f"会話が長すぎます({len(ids)} トークン、n_ctx {e.n_ctx})",
                                               "会話をやり直すか、max_tokens を減らしてください")
                            vecs = self.s.vectors(r)[0] if r is not None else None
                            q.put({"type": "column", "col": i, "n_prompt": len(ids)})
                            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                            from ..think import reasoning_count, reply_marks   # Inkling 2・思考あり: 思考の欄を <think> … </think> で見せる
                            marks = reply_marks(self.s, think_on) if (ink or think_on) else None
                            if think_on:                               # 思考はテンプレートが開いた <think> の中から始まる
                                q.put({"type": "text", "col": i, "text": marks.LEAD})

                            sent = [marks.LEAD] if think_on else []   # 流した断片(最後に、全文との差を足す)

                            def cb(_si, tok, _i=i, _dec=dec, _marks=marks, _sent=sent):
                                if stop.is_set():
                                    raise _Stopped()
                                mark = _marks.piece(tok) if _marks is not None else None
                                piece = _dec.decode(b"", final=True) + mark if mark is not None else _dec.decode(e.token_bytes(tok))
                                if piece:
                                    _sent.append(piece)
                                    q.put({"type": "text", "col": _i, "text": piece})
                            try:
                                out, winfo = generate_when(e, ctx, msgs, vecs, w, max_tokens=max_tokens, on_token=cb,
                                                           lora=self.s.lora_for(r), sampling=sampling)
                                text = marks.render(e, out.token_ids) if marks is not None else out.text
                                so_far = "".join(sent)
                                if marks is not None and text.startswith(so_far) and len(text) > len(so_far):
                                    # 思考の途中で長さの上限に当たった返事は、全文では思考の欄を閉じる。流した断片にも同じ閉じを足す
                                    q.put({"type": "text", "col": i, "text": text[len(so_far):]})
                                rt = None
                                if marks is not None:                  # 思考の長さ(画面の思考の欄の見出し)
                                    rt = reasoning_count(marks, out.token_ids)
                                q.put({"type": "end", "col": i, "text": text, "finish": out.finish, "n_gen": out.n_gen,
                                       "when": winfo, **({"reasoning_tokens": rt} if rt is not None else {})})
                            except _Stopped:
                                q.put({"type": "end", "col": i, "text": None, "finish": "stopped", "n_gen": None})
                                break
                    if self.s.warnings:
                        q.put({"type": "warn", "warnings": list(self.s.warnings)})
            except GneError as ex:
                q.put({"type": "error", "error": {"code": ex.code, "message": ex.message, "hint": ex.hint}})
            except Exception as ex:  # noqa: BLE001
                q.put({"type": "error", "error": {"code": "INTERNAL", "message": f"{type(ex).__name__}: {ex}"}})
            finally:
                q.put({"type": "done", "seconds": time.perf_counter() - t0})

        def events():
            yield _sse({"type": "start", "id": sid, "columns": len(cols)})
            th = threading.Thread(target=work, name=f"gne-steer-{sid}", daemon=True)
            th.start()
            try:
                while True:
                    if self.closing.is_set():         # サーバを止める: 生成を止めて配信を閉じる(トークンが流れていても)
                        break
                    try:
                        ev = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    yield _sse(ev)
                    if ev["type"] == "done":
                        break
            finally:
                stop.set()                        # 接続が切れたら生成も止める
                self._streams.pop(sid, None)
        return events()

    def stop(self, sid: str) -> dict:
        ev = self._streams.get(sid)
        if ev is not None:
            ev.set()
        return {"id": sid, "stopped": ev is not None}

    # --- fires(§5.5) ---------------------------------------------------------------------------------
    def fires(self, text: str, *, top: int = 50) -> dict:
        from ..fires import fires
        if not text or not text.strip():
            raise GneError("BAD_ARGS", "文章が空です")
        r, warns = self._gpu(lambda: fires(self.s, text, top=top, keep_max=True))
        fid = uuid.uuid4().hex[:8]
        with self._lock:
            self._fires[fid] = {"ids": r.pop("ids"), "max": r.pop("max_field"), "tokens": r["tokens"], "top": r["top"],
                                "layers": r["layers"], "norm": r["normalization"], "by_token": OrderedDict(), "heads": None}
            while len(self._fires) > FIRES_KEEP:
                self._fires.popitem(last=False)
        return {"id": fid, **r, "warnings": warns}

    def _fire(self, fid: str) -> dict:
        f = self._fires.get(fid)
        if f is None:
            raise GneError("NOT_FOUND", f"fires {fid} はもうありません", "文章をもう一度流してください")
        return f

    def fires_fields(self, fid: str, tok: int) -> tuple[bytes, list[int], dict]:
        """全層のスコア(層ごとの n_ff を順に並べた Float32Array)。tok = -1 なら全トークンでの |最大|、
        それ以外は position tok(1 始まり)の値。トークンの値は覚えていなければ prefill し直す(1 秒未満)。"""
        from ..fires import fire_scores
        f = self._fire(fid)
        if tok == -1:
            fields = f["max"]
        elif 1 <= tok < len(f["ids"]):
            fields = f["by_token"].get(tok)
            if fields is None:
                (kept, scores, _, _), _ = self._gpu(lambda: fire_scores(self.s, f["ids"], f["layers"]))
                fields = {L: s[tok - 1].astype(np.float32) for L, s in zip(kept, scores, strict=True)}
                with self._lock:
                    f["by_token"][tok] = fields
                    while len(f["by_token"]) > FIRES_TOKEN_KEEP:
                        f["by_token"].popitem(last=False)
        else:
            raise GneError("BAD_ARGS", f"tok は -1 か 1〜{len(f['ids']) - 1} です")
        m = self.s.meta
        sizes = [self.s.weights.n_units(L) for L in range(m.n_layer)]        # MoE の層は全専門家の通し番号(CHANGE-05)
        parts = [fields[L] if L in fields else np.full(n, np.nan, np.float32) for L, n in enumerate(sizes)]
        mx = float(max((np.nanmax(np.abs(p)) for p in parts if np.isfinite(p).any()), default=0.0))
        weak = sorted(int(L) for L, src in f["norm"].items() if src == "text_p99")   # 活性統計が無く文章内 p99 で割った層
        return b"".join(p.tobytes() for p in parts), sizes, {"tok": tok, "max": mx, "layers": sorted(fields), "text_p99": weak}

    def fires_neurons(self, fid: str, tok: int, *, lmin: int = 0, lmax: int | None = None, sign: str = "both",
                      thr: float = 0.0, q: str = "", limit: int = 100) -> dict:
        """そのトークン(-1 は全トークンの最大)で最も光るニューロン。層の範囲・符号・閾値・lens の語で絞る。"""
        body, sizes, meta = self.fires_fields(fid, tok)
        v = np.frombuffer(body, np.float32)
        offs = np.cumsum([0] + sizes)
        lmax = len(sizes) - 1 if lmax is None else lmax
        qq = q.casefold().strip()
        match = None
        if qq:
            voc = self.data.vocab_text()
            match = np.array([i for i, t in enumerate(voc) if qq in t.casefold()], dtype=np.int64)
        rows = []
        for L in range(max(0, lmin), min(len(sizes) - 1, lmax) + 1):
            x = v[offs[L]:offs[L + 1]]
            ok = np.isfinite(x) & (np.abs(x) >= thr)
            if sign == "+":
                ok &= x > 0
            elif sign == "-":
                ok &= x < 0
            if match is not None:
                ok &= self._lens_has(L, match, len(x))
            for n in np.nonzero(ok)[0]:
                rows.append((abs(float(x[n])), L, int(n), float(x[n])))
        rows.sort(reverse=True)
        out = []
        norm = self._fire(fid)["norm"]
        w = self.s.weights
        for _, L, n, sc in rows[:limit]:
            out.append({"layer": L, "neuron": n, "score": sc, "lens": self._lens_pole(L, n, sc >= 0),
                        "norm": norm.get(str(L))})
            if w.meta.n_expert and w.is_moe(L):                              # CHANGE-05: 専門家とその中の番号
                out[-1]["expert"], out[-1]["expert_neuron"] = w.moe_split(L, n)
        return {"tok": tok, "n_hits": len(rows), "neurons": out, "text_p99": meta["text_p99"]}

    def fires_heads(self, fid: str) -> tuple[bytes, list[int], dict]:
        """fires の文章で、各ヘッドが各トークンに払う注目(地図の fires_heads、CHANGE-04 G)。値は、そのトークンより後ろの
        位置からの注目の重みの平均(自分自身への注目は除く)。(ヘッド数, T) の Float32Array で、行の並びは meta の heads
        ([層, ヘッド])。最後のトークンは後ろが無いので NaN。パターンの無い線形注意の層は行に入れない。
        flash attention を切った prefill を 1 回(層が多ければ数回に分けて)流し、文章ごとに覚えておく。"""
        from ..attn import capture_attention
        f = self._fire(fid)
        if f["heads"] is not None:
            return f["heads"]
        arch, e = self.s.weights.arch, self.s.engine
        Ls = [L for L in range(self.s.meta.n_layer) if arch.layers[L].head_dim and arch.layers[L].mixer == "attention"]
        linear = [L for L in range(self.s.meta.n_layer) if arch.layers[L].head_dim and arch.layers[L].mixer != "attention"]
        if not Ls:
            raise GneError("ARCH_UNSUPPORTED", "このモデルには注目のパターンを持つ attention の層がありません")
        ids = f["ids"][:e.probe_ubatch]
        T = len(ids)
        nh = max(arch.layers[L].n_head for L in Ls)
        step = max(1, int(256e6 // (4 * nh * T * T)))           # 1 回に捕捉するパターンを 256 MB ほどまでに

        def fn():
            got = {}
            try:
                for i in range(0, len(Ls), step):
                    ac = capture_attention(self.s, [ids], layers=Ls[i:i + step], want_head_out=False)[0]
                    after = (T - 1 - np.arange(T)).astype(np.float32)             # 各トークンより後ろの位置の数
                    for L, P in ac.pattern.items():                               # P: (n_head, T, T)、因果マスクで上三角は 0
                        col = P.sum(axis=1) - np.diagonal(P, axis1=1, axis2=2)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            got[L] = np.where(after > 0, col / np.maximum(after, 1), np.nan).astype(np.float32)
            finally:
                e.free_attn_probe()
            return got
        got, warns = self._gpu(fn)
        heads = [[L, h] for L in sorted(got) for h in range(got[L].shape[0])]
        body = np.concatenate([got[L] for L in sorted(got)], axis=0).astype(np.float32).tobytes()
        meta = {"heads": heads, "n_tokens": T, "layers": sorted(got), "linear": linear, "truncated": T < len(f["ids"]),
                "warnings": warns}
        out = (body, [len(heads), T], meta)
        with self._lock:
            f["heads"] = out
        return out

    # --- HEAD パネルの Pattern(CHANGE-04 G) ---------------------------------------------------------------
    def attention(self, text: str, *, layer: int | None = None, head: int | None = None, pos: int = -1, top: int = 5,
                  system: str | None = None, chat: bool = False, compare: bool = False) -> dict:
        """gne heads attention(Session.attention)。layer と head を両方渡すと T × T のパターンも返る。
        compare = True なら、同じユーザーの発話を system あり(with)となし(without)のチャットで流し、両方を返す
        (ペルソナあり/なしの差分表示用。共通の末尾をそろえるのはブラウザ側)。"""
        if not text or not text.strip():
            raise GneError("BAD_ARGS", "文章が空です")
        if layer is not None:
            self.data._check(layer)
        system = (system or "").strip() or None
        if compare and not system:
            raise GneError("BAD_ARGS", "ペルソナあり/なしを比べるには system が要ります")

        def one(sys_, chat_):
            return self.s.attention(text, pos=pos, layer=layer, head=head, top=top, system=sys_, chat=chat_)
        if compare:
            r, warns = self._gpu(lambda: {"with": one(system, True), "without": one(None, True)})
            return {**r, "compare": True, "warnings": warns}
        r, warns = self._gpu(lambda: one(system, chat))
        return {**r, "compare": False, "warnings": warns}

    # --- HEAD パネルの Listen: 返事のトークンからの注目と、文脈の各トークンの方向への寄与 ---------------------------
    def listen(self, user: str, *, heads: str, system: str | None = None, reply: str | None = None, max_tokens: int = 64,
               direction: str | None = None, top: int = 20) -> dict:
        """gne heads listen(Session.heads_listen)。返事が空なら greedy に作る。"""
        reply = reply if reply and reply.strip() else None
        r, warns = self._gpu(lambda: self.s.heads_listen(user, heads=heads, system=system, reply=reply,
                                                         max_tokens=max(1, min(int(max_tokens), 256)),
                                                         direction=direction or None, top=top))
        return {**r, "warnings": warns}

    def _lens_pole(self, L: int, n: int, positive: bool) -> dict | None:
        """光った向きに対応する lens の極(正に光ったら + 極、負なら − 極)。steer lens があればそれ、無ければ logit lens。"""
        sl = self.data.steer_lens(L)
        if sl is not None and sl.done[n]:
            return {"src": "steer", "pole": "+" if positive else "−", "tokens": self.data.tok((sl.up_ids if positive else sl.down_ids)[n][:4])}
        ll = self.data.logit_lens(L)
        hit = np.nonzero(ll.neurons == n)[0] if ll is not None else []
        if len(hit):
            ids = (ll.up_ids if positive else ll.down_ids)[int(hit[0])]
            return {"src": "logit", "pole": "+" if positive else "−", "tokens": self.data.tok(ids[:4])}
        return None

    def _lens_has(self, L: int, match: np.ndarray, n_ff: int) -> np.ndarray:
        ok = np.zeros(n_ff, bool)
        sl = self.data.steer_lens(L)
        if sl is not None:
            ok |= (np.isin(sl.up_ids, match) | np.isin(sl.down_ids, match)).any(axis=1) & sl.done
        ll = self.data.logit_lens(L)
        if ll is not None:
            hit = (np.isin(ll.up_ids, match) | np.isin(ll.down_ids, match)).any(axis=1)
            ok[ll.neurons[hit]] = True
        return ok

    # --- reads you(1 ニューロンの活性をトークンごとに) -------------------------------------------------------
    def reads(self, L: int, n: int, text: str) -> dict:
        from ..fires import fire_ids, fire_scores
        if not 0 <= n < self.data._check(L):                                  # MoE の層は通し番号(CHANGE-05)
            raise GneError("BAD_ARGS", f"L{L} N{n} は範囲外です")

        def fn():
            ids = fire_ids(self.s, text)
            kept, scores, raw, norm = fire_scores(self.s, ids, [L])
            if L not in kept:
                raise GneError("ARCH_UNSUPPORTED", f"層 {L} の活性を捕捉できませんでした")
            toks = [self.s.engine.token_text(t, special=False) for t in ids]
            return {"first": toks[0], "tokens": toks[1:], "score": [float(x) for x in scores[0][:, n]],
                    "act": [float(x) for x in raw[0][:, n]], "normalization": norm[str(L)]}
        r, warns = self._gpu(fn)
        return {"layer": L, "neuron": n, **r, "skipped_position0": True, "warnings": warns}

    # --- レシピと書き出し --------------------------------------------------------------------------------
    def recipes(self) -> list[dict]:
        from ..steer import Recipe
        out = []
        for p in sorted(self.s.store.recipes_dir().glob("*.yaml")):
            try:
                r = Recipe.load(p)
            except GneError:
                continue
            out.append({"name": p.stem, "model_id": r.model_id, "dose_unit": r.dose_unit,
                        "units": [{"layer": u.layer, "neuron": u.neuron, "dose": u.dose, "kind": u.kind, "mode": u.mode,
                                   "k": u.k, "direction": u.direction, "head": u.head, "seek": getattr(u, "seek", None),
                                   "expert": u.expert,                                     # expert: MoE(CHANGE-05)
                                   # keyed(CHANGE-07): 鍵と強さ α(Unit.k、YAML の alpha)。方向の先頭の - は α の符号に畳んである
                                   **({"key": u.key, "alpha": u.k} if u.mode == "keyed" else {}),
                                   # nw(計算で作るニューロン): 鍵 2 本・組にするニューロン・ゲートの倍率・上限のしきい値、
                                   # 量子化の倍率(kscale)・成分を取り除く形(remove)・取り除く量の鍵(take)
                                   **({"key": u.key, "alpha": u.k, "key2": u.key2, "pair": u.pair, "s": u.s, "cap": u.cap,
                                       "kscale": u.kscale, "remove": u.remove, "take": u.take,
                                       **({"rank": u.rank} if u.kind == "map" else {})}       # FiSH+ の写像のユニット
                                      if u.mode == "nw" else {})} for u in r.units],
                        "ablate": r.ablate.to_dict() if r.ablate else None, "when": r.when, "sampling": r.sampling,
                        "proj_lora": r.proj_lora, "proj_lora_scale": float(r.proj_lora_scale),
                        "this_model": r.model_id in (None, self.s.meta.model_id)})
        return out

    def export(self, units: list[str], name: str, *, verify: bool = False, keyed: int = 0) -> dict:
        """control vector(add のユニットだけ)の書き出し。keyed は UI がレシピから外した鍵つきの書き込み(CHANGE-07)の数で、
        cvec には入らない(入力の活性に鍵が反応するときだけ書くので定数の足し算にならない)ことを警告に出す。keyed のレシピは
        headproj_export のジョブ(LoRA・焼き込み)で書き出す。"""
        import re
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"名前 {name!r} は英数字・_・-・. だけにしてください")
        path = self.s.store.root / "export" / f"{name}.cvec.gguf"
        recipe = self.s.recipe(units=list(units), dose_unit="rel", name=name)        # GGUF の中のレシピにも名前を入れる
        r, warns = self._gpu(lambda: self.s.export_cvec(recipe, path, verify=verify))
        if keyed:
            warns = [f"鍵つきの書き込み(keyed、{int(keyed)} 個)は control vector に入らないので外しました(入力の活性に鍵が反応するときだけ"
                     "書くので、定数の足し算にならない)。レシピのタブの「LoRA・焼き込み」(headproj_export)で書き出してください", *warns]
        saved = (self.s.store.recipes_dir() / f"{name}.yaml").exists()
        return {**r, "file": f"{name}.cvec.gguf", "url": f"/api/export/file/{name}.cvec.gguf", "warnings": warns,
                "recipe_saved": saved}

    def nw_export(self, units: list[str], name: str) -> dict:
        """計算で作るニューロン(mode: nw)のユニットを LoRA アダプタ(<root>/export/<名前>-nw.lora.gguf)に書き出す。"""
        import re
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"名前 {name!r} は英数字・_・-・. だけにしてください")
        file = f"{name}-nw.lora.gguf"
        recipe = self.s.recipe(units=list(units), name=name)
        r, warns = self._gpu(lambda: self.s.nw_export(recipe, self.s.store.root / "export" / file))
        return {"file": file, "url": f"/api/export/file/{file}", "bytes": r["bytes"], "nw": r["nw"], "warnings": warns}

    def export_path(self, file: str) -> Path:
        p = (self.s.store.root / "export" / file).resolve()
        if p.parent != (self.s.store.root / "export").resolve() or not p.name.endswith((".cvec.gguf", ".lora.gguf")) or not p.exists():
            raise GneError("NOT_FOUND", f"{file} はありません")
        return p

    # --- ジョブ(§8.3) ----------------------------------------------------------------------------------
    def job_events(self, job_id: str):
        job = self.jobs.get(job_id)

        def events():
            last = None
            while True:
                v = job.view()
                key = (v["status"], v["done"], v["total"], v["stage"])
                if key != last:
                    yield _sse(v)
                    last = key
                if v["status"] in ("done", "error", "cancelled") or self.closing.is_set():
                    break
                time.sleep(0.5)
        return events()


def _sse(d: dict) -> str:
    return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"
