"""UI が読むデータ(別冊 §4.3 overlay、§4.6 hover、§5 NEURON、§6 layers ビュー)。

保存済みの結果(sweep の units / rollout、steer lens、logit lens、逆引きの方向、活性統計、名前)を
層ごとに読み、ファイルの更新時刻が変わるまでメモリに置く。計算はしない(逆引きの cos だけは重みとの内積)。
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np

from ..dossier import (
    _directions,
    _lens_paths,
    _names,
    _read_jsonl,
    _units_files,
    gain_tried,
    unit_evals,
)
from ..steer import GneError

FIELDS = ("sweep", "sweep_null", "steer_kl", "logit_peak", "act_q999", "named", "expert_usage")   # と "cos:<方向>"・"writers:<名前>"・"experts:<名前>"
HEAVY = ("token_ids", "logprob", "top_ids", "top_lps")                             # rollout のうち UI で使わない欄


def piece_text(b: bytes) -> str:
    """トークンのバイト列を文字列に。UTF-8 として途中で切れているもの(バイト単位の BPE の断片)は <0xE6> の形で見せる。"""
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"<0x{x:02X}>" for x in b)


def _mtime(p: Path) -> float | None:
    try:
        return p.stat().st_mtime
    except OSError:
        return None


class UIData:
    def __init__(self, session):
        self.s = session
        self._cache: dict = {}
        self._locks: dict = {}
        self._guard = threading.Lock()
        self._guard_scores = threading.Lock()   # 候補の採点のファイルは 1 つずつ書く

    # --- キャッシュ(キーごとのロック。ファイルの更新時刻が変わったら読み直す) --------------------------------
    def _get(self, key, paths: list[Path], build):
        stamp = tuple(_mtime(p) for p in paths)
        hit = self._cache.get(key)
        if hit is not None and hit[0] == stamp:
            return hit[1]
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            hit = self._cache.get(key)
            if hit is not None and hit[0] == stamp:
                return hit[1]
            val = build()
            self._cache[key] = (stamp, val)
            return val

    def vocab_text(self) -> list[str]:
        if "vocab" not in self._cache:
            self._cache["vocab"] = (None, [piece_text(p) for p in self.s.vocab.pieces])
        return self._cache["vocab"][1]

    def tok(self, ids) -> list[str]:
        """語番号 → 文字列(推論エンジンを読み込まずに、語彙だけから)。-1 は飛ばす。"""
        v = self.vocab_text()
        return [v[int(i)] for i in ids if 0 <= int(i) < len(v)]

    def _check(self, L: int) -> int:
        if not 0 <= L < self.s.meta.n_layer:
            raise GneError("BAD_ARGS", f"層 {L} は範囲外です")
        return self.s.weights.n_units(L)             # MoE の層は全専門家の通し番号(CHANGE-05)

    def names(self) -> dict[str, str]:
        p = self.s.store.root / "names" / f"{self.s.meta.model_id}.json"
        return self._get("names", [p], lambda: _names(self.s))

    def steer_lens(self, L: int):
        from ..lens import SteerLens
        _, sp = _lens_paths(self.s, L)
        return self._get(("steer", L), [sp], lambda: SteerLens.load(sp) if sp.exists() else None)

    def logit_lens(self, L: int):
        from ..lens import LogitLens
        lp, _ = _lens_paths(self.s, L)
        return self._get(("logit", L), [lp], lambda: LogitLens.load(lp) if lp.exists() else None)

    def act(self, L: int):
        from ..stats import ActStats
        ap = self.s.store.act_path(self.s.meta.model_id, L)
        return self._get(("act", L), [ap], lambda: ActStats.load(ap) if ap.exists() else None)

    def cos(self, name: str, L: int) -> np.ndarray | None:
        from ..dossier import _cos_for_layer
        path = dict(_directions(self.s)).get(name)
        if path is None:
            raise GneError("NOT_FOUND", f"逆引きの方向 {name!r} がありません", "gne reverse --contrast で作る")
        return self._get(("cos", name, L), [path], lambda: _cos_for_layer(self.s, np.load(path), L))

    def connections(self):
        from ..connections import Connections
        p = self.s.store.connections_path(self.s.meta.model_id)
        return self._get("connections", [p], lambda: Connections(p) if p.exists() else None)

    def layout(self, L: int, kind: str) -> np.ndarray | None:
        p = self.s.store.layout_dir(self.s.meta.model_id) / f"{kind}_L{L}.npy"
        return self._get(("layout", kind, L), [p], lambda: np.load(p).astype(np.int32) if p.exists() else None)

    def run_list(self) -> list[dict]:
        """rollout のある run(sweep・逆引きの確かめ)と、埋め込み(umap.json)の有無。"""
        d = self.s.store.runs_dir(self.s.meta.model_id)
        out = []
        for p in sorted(d.glob("*.jsonl")):
            if p.name.endswith(".units.jsonl"):
                continue
            name = p.name.removesuffix(".jsonl")
            out.append({"run": name, "embedded": (d / f"{name}.umap.json").exists(), "size": p.stat().st_size})
        return out

    def embeddings(self, run: str) -> dict | None:
        p = self.s.run_path(run).with_name(f"{run}.umap.json")
        return self._get(("umap", run), [p], lambda: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)

    def layouts(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for p in sorted(self.s.store.layout_dir(self.s.meta.model_id).glob("*_L*.npy")):
            kind, L = p.stem.rsplit("_L", 1)
            out.setdefault(kind, []).append(int(L))
        return {k: sorted(v) for k, v in out.items()}

    def links(self, L: int, n: int, k: int = 14) -> dict:
        """開いたニューロンの connections(Details と direct links)。相手の lens は、押される向きの極(書き込む先)と、
        相手が + に光ったときに書く語(駆動するもの)。"""
        from ..connections import lens_tokens
        c = self.connections()
        if c is None:
            raise GneError("NOT_FOUND", "connections がありません", "層の右クリックの「connections」(全層ペア、CPU)で作れます")
        self._check(L)
        out = {}
        for way in ("down", "up"):
            rows = []
            for (a, b, z, s) in c.edges(L, n, way, k):
                pole = ("+" if s > 0 else "-") if way == "down" else "+"
                words = [t for t in self.tok(lens_tokens(self, a, b, pole, 6)) if not t.startswith("<0x")][:4]   # バイト単位の語は外す
                rows.append({"layer": a, "neuron": b, "z": round(z, 2), "sign": s, "lens": words,
                             "name": self.names().get(f"{a}:{b}")})
            out[way] = rows
        return {"layer": L, "neuron": n, **out, "meta": {k_: c.meta[k_] for k_ in ("k", "window", "rho_scaled")}}

    def runs(self, L: int) -> list[dict]:
        """層 L の sweep の run(units.jsonl ごと)。ニューロンの多い順。"""
        files = [(p, d) for p, layer, d in _units_files(self.s) if layer == L]

        def build():
            out = []
            for p, design in files:
                units = _read_jsonl(p)
                neu = [u for u in units if u["kind"] == "neuron"]
                ctrl = [u for u in units if u["kind"] == "random"]
                out.append({"run": p.name.removesuffix(".units.jsonl"), "design": design, "units": units,
                            "n_neurons": len(neu), "n_controls": len(ctrl),
                            "floor": max((u["mass"] for u in ctrl), default=None)})
            out.sort(key=lambda r: -r["n_neurons"])
            return out
        return self._get(("runs", L), [p for p, _ in files], build)

    def _run(self, L: int, run: str | None) -> dict | None:
        rs = self.runs(L)
        if run is None:
            return rs[0] if rs else None
        hit = next((r for r in rs if r["run"] == run), None)
        if hit is None:
            raise GneError("NOT_FOUND", f"層 {L} に run {run!r} がありません")
        return hit

    def records(self, run: str) -> tuple[list[dict], dict]:
        """run の rollout(重い欄を除く)と meta.json。"""
        p = self.s.run_path(run)
        meta = p.with_name(p.name.removesuffix(".jsonl") + ".meta.json")

        def build():
            recs = []
            for r in _read_jsonl(p):
                for k in HEAVY:
                    r.pop(k, None)
                recs.append(r)
            return recs, (json.loads(meta.read_text()) if meta.exists() else {})
        return self._get(("records", run), [p, meta], build)

    def warm(self) -> None:
        """初回の待ちを減らすため、裏で先に読んでおく(rollout と、全層の逆引き cos)。失敗しても UI は動く。"""
        try:
            for p, _L, _ in _units_files(self.s):
                self.records(p.name.removesuffix(".units.jsonl"))
            for name, path in _directions(self.s):
                for L in (int(x) for x in np.load(path)["layers"]):
                    if 0 <= L < self.s.meta.n_layer:
                        self.cos(name, L)
        except Exception:  # noqa: BLE001
            pass

    # --- overlay の値(§4.3): Float32Array[n_ff]、データの無いニューロンは NaN --------------------------------
    def field(self, L: int, name: str, *, run: str | None = None) -> tuple[np.ndarray, dict]:
        n_ff = self._check(L)
        v = np.full(n_ff, np.nan, np.float32)
        meta: dict = {"layer": L, "field": name, "has": False}
        if name in ("sweep", "sweep_null"):
            r = self._run(L, run)
            if r is not None:
                for u in r["units"]:
                    if u["kind"] == "neuron" and 0 <= u["neuron"] < n_ff:
                        x = u["mass"] if name == "sweep" else u["null_pct"]
                        v[u["neuron"]] = np.nan if x is None else x
                meta.update(has=True, run=r["run"], design=r["design"], floor=r["floor"])
        elif name == "steer_kl":
            sl = self.steer_lens(L)
            if sl is not None and sl.done.any():
                d = sl.done
                kp, kn = sl.kl_pos, sl.kl_neg
                v[d] = np.where(kp[d] >= kn[d], kp[d], -kn[d])           # 大きい方の KL、符号はその向き
                nulls = [sl.null(sg) for sg in ("pos", "neg")]
                meta.update(has=True, n_done=int(d.sum()),
                            null_p95=[float(np.percentile(x, 95)) if x.size else None for x in nulls])
        elif name == "logit_peak":
            ll = self.logit_lens(L)
            if ll is not None:
                ok = ll.neurons < n_ff
                v[ll.neurons[ok]] = ll.peak_z[ok]
                meta.update(has=True)
        elif name == "act_q999":
            a = self.act(L)
            if a is not None:
                v[:] = a.q999.reshape(-1)[:n_ff]
                meta.update(has=True)
        elif name == "expert_usage":                                     # CHANGE-05: 専門家の選択率(その専門家のニューロン全部に同じ値)
            a = self.act(L)
            if a is not None and a.is_moe:
                rate = a.n_routed / max(a.n_tokens, 1)
                v[:] = np.repeat(rate, n_ff // len(rate)).astype(np.float32)
                meta.update(has=True, n_tokens=a.n_tokens, rate=[float(x) for x in rate])
        elif name.startswith("experts:"):                                # 専門家の対照分析の z
            from ..experts import load_expert_candidates
            li = self.s.weights.arch.layers[L]
            if li.ffn.startswith("moe"):
                try:
                    rows = [x for x in load_expert_candidates(self.s, name[8:]) if x["layer"] == L]
                except GneError:
                    rows = []
                for x in rows:
                    v[x["expert"] * li.n_ff:(x["expert"] + 1) * li.n_ff] = x["z"]
                meta.update(has=bool(rows), experts={str(x["expert"]): {k: x[k] for k in ("z", "usage_shift", "contrib_cos", "null_pct")}
                                                     for x in rows})
        elif name == "named":
            for k in self.names():
                if ":H" in k:                                            # ヘッドの名前("L:Hh")はシートに無い
                    continue
                LL, n = (int(x) for x in k.split(":"))
                if LL == L and 0 <= n < n_ff:
                    v[n] = 1.0
            meta.update(has=bool(np.isfinite(v).any()))
        elif name.startswith("cos:"):
            c = self.cos(name[4:], L)
            if c is not None:
                v[:] = c[:n_ff]
                meta.update(has=True)
        elif name.startswith("writers:"):                                # 書き手の強さ(gne writers)の寄与
            from ..writers import load_layer
            c = load_layer(self.s, name[8:], L)
            if c is not None:
                v[:] = c["contrib"][:n_ff]
                meta.update(has=True)
        else:
            raise GneError("BAD_ARGS", f"overlay {name!r} はありません", f"{', '.join(FIELDS)}, cos:<方向>, writers:<名前>, experts:<名前>")
        return v, meta

    # --- hover(§4.6): steer ±6・logit ±6 の語番号と KL± ------------------------------------------------------
    def hover(self, L: int) -> tuple[bytes, dict]:
        n_ff = self._check(L)
        ids = np.full((n_ff, 24), -1, np.int32)
        kl = np.full((n_ff, 2), np.nan, np.float32)
        meta = {"layer": L, "steer": False, "logit": False}
        sl = self.steer_lens(L)
        if sl is not None and sl.done.any():
            d = sl.done
            k = min(6, sl.up_ids.shape[1])
            ids[d, 0:k] = sl.up_ids[d, :k]
            ids[d, 6:6 + k] = sl.down_ids[d, :k]
            kl[d, 0], kl[d, 1] = sl.kl_pos[d], sl.kl_neg[d]
            meta["steer"] = True
        ll = self.logit_lens(L)
        if ll is not None:
            ok = ll.neurons < n_ff
            k = min(6, ll.up_ids.shape[1])
            ids[ll.neurons[ok], 12:12 + k] = ll.up_ids[ok, :k]
            ids[ll.neurons[ok], 18:18 + k] = ll.down_ids[ok, :k]
            meta["logit"] = True
        return ids.tobytes() + kl.tobytes(), meta

    # --- LIST の rank(§2): 層の run ごとのユニット要約 ---------------------------------------------------------
    def layer_units(self, L: int) -> dict:
        self._check(L)
        names = self.names()
        out = []
        for r in self.runs(L):
            rows = []
            for u in r["units"]:
                d8 = u.get("dose", {}).get("+0.8") or {}
                rows.append({"kind": u["kind"], "neuron": u["neuron"], "rank": u.get("rank"), "mass": u["mass"],
                             "null_pct": u["null_pct"], "z": u.get("z"), "words": [w for w, _, _ in u["words"][:5]],
                             "distinct4": d8.get("distinct4"),
                             "name": names.get(f"{L}:{u['neuron']}") if u["kind"] == "neuron" else None})
            out.append({"run": r["run"], "design": r["design"], "n_neurons": r["n_neurons"],
                        "n_controls": r["n_controls"], "floor": r["floor"], "units": rows})
        return {"layer": L, "runs": out}

    # --- NEURON パネル(§5): Examples の格子と Details --------------------------------------------------------
    def unit(self, L: int, n: int, *, kind: str = "neuron", run: str | None = None) -> dict:
        n_ff = self._check(L)
        if kind not in ("neuron", "random"):
            raise GneError("BAD_ARGS", "kind は neuron / random です")
        if kind == "neuron" and not 0 <= n < n_ff:
            raise GneError("BAD_ARGS", f"L{L} N{n} は範囲外です")
        tok = self.tok
        out: dict = {"layer": L, "neuron": n, "kind": kind, "name": None, "down_norm": None, "sweep": None,
                     "steer_lens": None, "logit_lens": None, "directions": {}, "activation": None}
        moe = kind == "neuron" and bool(self.s.meta.n_expert) and self.s.weights.is_moe(L)
        if kind == "neuron":
            out["name"] = self.names().get(f"{L}:{n}")
            if self.s.weights.inkling is None:            # Inkling 2: 重みの中身は読まない(inkling.py)
                out["down_norm"] = float(self.s.weights.down_norms(L)[n])
        if moe:                                           # CHANGE-05 G: MoE の層は通し番号 n = 専門家 × n_ff + n
            e, k = self.s.weights.moe_split(L, n)
            out.update(expert=e, expert_neuron=k, semantics="direction", address=f"L{L} E{e} N{k}")

        # sweep: 指定の run、無ければこのユニットを含む run のうちニューロンの多いもの。
        # 指定の run に順位表(units.jsonl)が無いとき(逆引きの確かめの run など)は、ほかの run に戻して注記する
        runs = self.runs(L)
        if run:
            hit = [r for r in runs if r["run"] == run]
            if hit:
                runs = hit
            else:
                out["note_run"] = run
        for r in runs:
            if r is None:
                continue
            u = next((x for x in r["units"] if x["kind"] == kind and x["neuron"] == n), None)
            if u is None:
                continue
            recs, meta = self.records(r["run"])
            mine = [x for x in recs if x["kind"] == kind and x["neuron"] == n]
            base = {x["prompt"]: x for x in recs if x["kind"] == "baseline"}
            n_rank = r["n_neurons"] if kind == "neuron" else r["n_controls"]
            out["sweep"] = {"run": r["run"], "design": r["design"], "rank": u.get("rank"), "n_ranked": n_rank,
                            "mass": u["mass"], "null_pct": u["null_pct"], "z": u.get("z"), "floor": r["floor"],
                            "words": [[w, c, z, u["per_prompt"].get(w, [])] for w, c, z in u["words"][:20]],
                            "dose_table": [{"dose": k, **v} for k, v in sorted(u.get("dose", {}).items(),
                                                                                key=lambda kv: float(kv[0]))],
                            "examples": _examples(mine, base, meta.get("prompts", {}))}
            break

        if out.pop("note_run", None) and out["sweep"] is not None:
            out["note"] = f"run {run} には順位表が無いので、この層のほかの run({out['sweep']['run']})の結果を出しています"
            out["note_args"] = {"run": run, "other": out["sweep"]["run"]}                # UI が自分の言語で組み立てる
        if kind == "neuron":
            sl = self.steer_lens(L)
            if sl is not None and sl.done[n]:
                null = sl.null("pos")
                out["steer_lens"] = {"up": tok(sl.up_ids[n]), "down": tok(sl.down_ids[n]),
                                     "kl_up": float(sl.kl_pos[n]), "kl_down": float(sl.kl_neg[n]),
                                     "kl_null_p95": float(np.percentile(null, 95)) if null.size else None,
                                     "pct_up": float(sl.null_pct(sl.kl_pos[n], "pos")),
                                     "pct_down": float(sl.null_pct(sl.kl_neg[n], "neg")), "dose": sl.config["dose"]}
            ll = self.logit_lens(L)
            if ll is not None:
                hit = np.nonzero(ll.neurons == n)[0]
                if hit.size:
                    i = int(hit[0])
                    out["logit_lens"] = {"up": tok(ll.up_ids[i]), "down": tok(ll.down_ids[i]),
                                         "up_z": [float(x) for x in ll.up_z[i]], "down_z": [float(x) for x in ll.down_z[i]],
                                         "peak_z": float(ll.peak_z[i])}
            for name, _ in (_directions(self.s) if self.s.weights.inkling is None else []):   # Inkling 2: 重みとの cos は計算しない
                c = self.cos(name, L)
                if c is not None:
                    out["directions"][name] = {"cos": float(c[n]), "rank_in_layer": int((np.abs(c) > abs(c[n])).sum()) + 1}
            a = self.act(L)
            if a is not None:
                f = (lambda x: float(x.reshape(-1)[n]))            # MoE の層は (n_expert, n_ff_exp) を通し番号で引く
                out["activation"] = {"absmax": f(a.absmax), "q999": f(a.q999), "q99": f(a.q99), "rms": f(a.rms), "mean": f(a.mean)}
                if a.is_moe:                                       # その専門家が選ばれたトークンだけで数えた値
                    e = n // a.absmax.shape[1]
                    out["activation"].update(n_routed=int(a.n_routed[e]), reliable=bool(a.n_routed[e] >= 200))
            out["evals"] = unit_evals(self.s, L, n)
            out["gain_k"] = gain_tried(self.s, L, n)
        out["coverage"] = {k: bool(out[k]) for k in ("sweep", "steer_lens", "logit_lens", "directions", "activation")}
        return out

    # --- HEAD パネル(CHANGE-04 G): 保存済みのヘッドの対照分析と、ヘッドの調書 ------------------------------------
    def _heads_paths(self, name: str) -> tuple[Path, Path]:
        import re
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"対照分析の名前 {name!r} が不正です")
        d = self.s.store.heads_dir(self.s.meta.model_id)
        return d / f"{name}.json", d / f"{name}.candidates.jsonl"

    def heads_summary(self, name: str) -> dict | None:
        """gne heads contrast の要約(<name>.json)。無ければ None。"""
        p, _ = self._heads_paths(name)
        return self._get(("heads_sum", name), [p], lambda: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None)

    def writers_list(self) -> list[dict]:
        """保存済みの書き手の分析(gne writers)と、寄与のある層。"""
        d = self.s.store.root / "writers" / self.s.meta.model_id
        out = []
        for p in sorted(d.glob("*.json"), key=lambda q: -q.stat().st_mtime) if d.exists() else []:
            try:
                x = json.loads(p.read_text())
            except ValueError:
                continue
            Ls = [r["layer"] for r in x["layers"] if r.get("mlp_to_ref") is not None]
            out.append({"name": x["name"], "ref_layer": x["ref_layer"], "totals": x["totals"], "layers": Ls})
        return out

    def writers_summary(self, name: str) -> dict:
        p = self.s.store.root / "writers" / self.s.meta.model_id / f"{name}.json"
        if not re.fullmatch(r"[\w.\-]+", name) or not p.exists():
            raise GneError("FILE_NOT_FOUND", f"書き手の分析 {name} がありません")
        return json.loads(p.read_text())

    def heads_list(self) -> list[dict]:
        """保存済みのヘッドの対照分析(新しい順)。地図の overlay heads:<name> と HEAD パネルの Contrast に使う。"""
        d = self.s.store.heads_dir(self.s.meta.model_id)
        out = []
        for p in sorted(d.glob("*.json"), key=lambda p: -p.stat().st_mtime):
            name = p.name.removesuffix(".json")
            if not (d / f"{name}.candidates.jsonl").exists():
                continue
            try:
                s = self.heads_summary(name)
            except (OSError, ValueError, GneError):
                continue
            if s:
                out.append({"name": name, "n_heads": s.get("n_heads"), "layers": s.get("layers"), "direction": s.get("direction"),
                            "n_prompts": s.get("n_prompts"), "n_with_triggers": s.get("n_with_triggers"),
                            "floors": s.get("floors")})
        return out

    def heads_one(self, name: str) -> dict:
        """1 つの対照分析: 要約(top は除く)と全ヘッドの行(z の大きい順)。対照集合の YAML が読めれば、
        その system_a / system_b とプロンプトごとのトリガーも添える(Pattern タブで同じ会話を見るため)。"""
        from ..heads import load_candidates, load_triggers
        p, cp = self._heads_paths(name)
        s = self.heads_summary(name)
        if s is None or not cp.exists():
            raise GneError("NOT_FOUND", f"ヘッドの対照分析 {name} がありません", "gne heads contrast で作れます")

        def build():
            out = {k: v for k, v in s.items() if k != "top"}
            out["rows"] = load_candidates(self.s, name)
            out["system_a"] = out["system_b"] = None
            out["triggers"] = None
            try:
                from ..direction import load_contrast
                cs, _ = load_contrast(s["contrast"])
                trig = load_triggers(s["contrast"], cs)
                out.update(system_a=cs.system_a, system_b=cs.system_b,
                           triggers={u: t for u, t in zip(cs.user_prompts, trig, strict=True) if t})
            except Exception:  # noqa: BLE001
                pass                                                    # 対照集合が動いていても要約と行は見せる
            return out
        return self._get(("heads_one", name), [p, cp], build)

    def head(self, L: int, h: int, *, lens: bool = True) -> dict:
        """ヘッドの調書(gne.heads.head_dossier)。W_O ブロックの logit lens は重みだけで決まるので 1 回だけ計算して覚える
        (語彙全体との内積なので大きいモデルでは数秒。lens=False なら覚えていればそれ、無ければ None で先に返す)。
        保存済みの対照分析ごとに、その基準値(中立どうしの差の p95)も添える。"""
        self._check(L)
        d = self.s.head(L, h, lens=False)
        key = ("head_lens", L, h)
        if lens:
            d["logit_lens"] = self._get(key, [], lambda: self.s.head(L, h, lens=True)["logit_lens"])
        else:
            hit = self._cache.get(key)
            d["logit_lens"] = hit[1] if hit else None
        for c in d["contrasts"]:
            try:
                sm = self.heads_summary(c["name"]) or {}
            except GneError:
                sm = {}
            c["floors"] = sm.get("floors")
            c["direction"] = sm.get("direction")
        try:
            d["causal"] = self.head_causal(L, h)
        except (OSError, ValueError, GneError):
            d["causal"] = []
        return d

    # --- CHANGE-06 G: 因果スクリーニング(gne heads causal)と強さの配分(gne heads allocate) ------------------------
    def _causal_paths(self, name: str) -> tuple[Path, Path, Path]:
        from ..causal import causal_paths
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"因果スクリーニングの名前 {name!r} が不正です")
        pj, ps = causal_paths(self.s, name)
        return pj, ps, pj.with_name(f"{name}.alloc.json")

    def causal_rows(self, name: str) -> list[dict]:
        """<name>.causal.jsonl の全行(ablate と marginal)。"""
        from ..causal import load_causal
        pj, _, _ = self._causal_paths(name)
        return self._get(("causal_rows", name), [pj], lambda: load_causal(self.s, name) if pj.exists() else [])

    def causal_summary(self, name: str) -> dict | None:
        _, ps, _ = self._causal_paths(name)
        return self._get(("causal_sum", name), [ps], lambda: json.loads(ps.read_text(encoding="utf-8")) if ps.exists() else None)

    def causal_alloc(self, name: str) -> dict | None:
        """gne heads allocate の結果(<name>.alloc.json)。無ければ(読めなければ)None。"""
        _, _, pa = self._causal_paths(name)

        def build():
            try:
                return json.loads(pa.read_text(encoding="utf-8")) if pa.exists() else None
            except ValueError:
                return None
        return self._get(("causal_alloc", name), [pa], build)

    def causal_list(self) -> list[dict]:
        """保存済みの因果スクリーニング(新しい順)。地図の overlay causal:<name>(ablate)・eta:<name>(marginal)と
        HEAD パネルの Causal に使う。モードごとの層と行の数、配分の結果があるかも添える。"""
        from ..causal import list_causal
        out = []
        for x in list_causal(self.s):
            try:
                rows = self.causal_rows(x["name"])
            except (OSError, ValueError, GneError):
                continue
            layers: dict[str, set] = {}
            for r in rows:
                layers.setdefault(r.get("mode") or "ablate", set()).add(int(r["layer"]))
            al = self.causal_alloc(x["name"])
            out.append({**x, "modes": sorted(set(x.get("modes") or []) | set(layers)),
                        "layers": {m: sorted(v) for m, v in layers.items()},
                        "n_rows": {m: sum(1 for r in rows if (r.get("mode") or "ablate") == m) for m in layers},
                        "alloc": al is not None, "recommended": al.get("recommended") if al else None})
        out.sort(key=lambda x: x.get("updated") or "", reverse=True)
        return out

    def causal_one(self, name: str) -> dict:
        """1 つの因果スクリーニング: まとめ(.causal.json)、全ヘッドの行、配分の結果(あれば)。"""
        s = self.causal_summary(name)
        rows = self.causal_rows(name)
        if s is None and not rows:
            raise GneError("NOT_FOUND", f"因果スクリーニング {name} がありません", "gne heads causal で作れます")
        s = s or {}
        return {"name": name, "direction": s.get("direction"), "score_layers": s.get("score_layers"), "primary": s.get("primary"),
                "base_scores": s.get("base_scores"), "layer_rows": s.get("layer_rows") or [],
                "modes": sorted(set((s.get("modes") or {}).keys()) | {r.get("mode") or "ablate" for r in rows}),
                "spearman_ablate_marginal": s.get("spearman_ablate_marginal"), "updated": s.get("updated"),
                "n_a": s.get("n_a"), "n_b": s.get("n_b"), "rows": rows, "alloc": self.causal_alloc(name)}

    def head_causal(self, L: int, h: int) -> list[dict]:
        """開いたヘッドの、保存済みの因果スクリーニングごとの行(ablate・marginal)と、そのモードでの順位。"""
        out = []
        for x in self.causal_list():
            rows = self.causal_rows(x["name"])
            mine = [r for r in rows if r["layer"] == L and r["head"] == h]
            if not mine:
                continue
            rank = {}
            for r in mine:
                m = r.get("mode") or "ablate"
                key = "eta" if m == "marginal" else "causal_max"
                same = sorted((y for y in rows if (y.get("mode") or "ablate") == m), key=lambda y: -(y.get(key) or 0))
                rank[m] = {"rank": 1 + next(i for i, y in enumerate(same) if y is r), "n": len(same)}
            s = self.causal_summary(x["name"]) or {}
            out.append({"name": x["name"], "direction": x.get("direction"), "primary": x.get("primary"),
                        "score_layers": x.get("score_layers"), "base_scores": s.get("base_scores"), "rows": mine, "rank": rank})
        return out

    # --- CHANGE-06 G: 方向(gne direction)の速い指標。direction ビュー・recipe タブの proj の方向 ------------------
    def directions_list(self) -> list[dict]:
        """gne direction で作った方向セット(逆引きの方向は入れない)。基準層(gne direction score で記録したもの)など。"""
        from ..direction import base_layer_of
        d = self.s.store.direction_dir(self.s.meta.model_id)
        out = []
        for p in sorted(d.glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            name = p.name.split(".")[0]
            try:
                ds = self.s.direction_set(name)
            except (OSError, ValueError, KeyError, GneError):
                continue
            if ds.path.resolve() != p.resolve():                 # 同じ名前の逆引きの方向など
                continue
            src = ds.meta.get("source")
            out.append({"name": name, "layers": sorted(ds.raw), "base_layer": base_layer_of(ds),
                        "positions": ds.meta.get("positions"), "base_positions": ds.meta.get("base_positions"),
                        "method": ds.meta.get("method"), "source": src, "contrast_ok": bool(src) and Path(str(src)).exists(),
                        "thinking": bool(ds.meta.get("thinking")),       # 思考ありで作った方向か(前の版の方向は思考なし)
                        "n": {"A": ds.meta.get("n_rows_A"), "B": ds.meta.get("n_rows_B")}})
        return out

    def direction_one(self, name: str) -> dict:
        """方向セット 1 つ: 一覧の項目に、層どうしの方向の cos(行列)と、層ごとの mean_A − mean_B の長さ。モデルは使わない。"""
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"方向の名前 {name!r} が不正です")
        it = next((x for x in self.directions_list() if x["name"] == name), None)
        if it is None:
            raise GneError("NOT_FOUND", f"方向 {name} がありません", "gne direction --contrast <対照集合> で作れます")
        ds = self.s.direction_set(name)

        def build():
            Ls = sorted(ds.raw)
            U = np.stack([ds.unit(L) for L in Ls]).astype(np.float64)
            return {"cos": np.round(U @ U.T, 5).tolist(), "norm": [float(np.linalg.norm(ds.raw[L])) for L in Ls]}
        return {**it, **self._get(("direction_cos", name), [ds.path], build)}

    def recipe_extras(self, name: str) -> dict:
        """保存したレシピの、proj・keyed のユニット(CHANGE-06・07)が使う方向の既定(default_direction)と方向の層
        (direction_layer)、keyed のユニットが使う鍵の既定(default_key)。"""
        import yaml
        p = self.s.store.recipes_dir() / f"{name}.yaml"

        def build():
            try:
                d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            except (OSError, ValueError, yaml.YAMLError):
                d = {}
            if not isinstance(d, dict):
                d = {}
            return {"default_direction": d.get("default_direction") or None, "direction_layer": str(d.get("direction_layer") or "own"),
                    "default_key": None if d.get("default_key") in (None, "") else str(d["default_key"]),
                    # v0.9.0: 射影の補正の記録(postnorm / none)。記録の無い古いレシピは "unrecorded"(画面で知らせ続ける)
                    "proj_correction": d.get("proj_correction") if d.get("proj_correction") in ("postnorm", "none") else "unrecorded"}
        return self._get(("recipe_extras", name), [p], build)

    # --- CHiPS で残った場面から keyed の JSON を作る(鍵のタブの「CHiPS で残った場面から作る」) --------------------------------
    def behave_list(self) -> list[dict]:
        """保存した behave の結果(<root>/behave/<model_id>/*.json、新しい順)の要約: 名前・質問の数・種・長さ・判定の正規表現と
        ラベル・当てたレシピの名前・種ごとの数(一致・ラベル・空・繰り返し)・質問の記録があるか。返事は返さない。"""
        import time
        d = self.s.store.root / "behave" / self.s.meta.model_id
        files = sorted(d.glob("*.json"), key=lambda q: -(_mtime(q) or 0.0)) if d.is_dir() else []
        out = []
        for p in files:
            def build(p=p):
                try:
                    x = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return None
                if not isinstance(x, dict) or not isinstance(x.get("runs"), list):
                    return None
                rec = x.get("recipe") if isinstance(x.get("recipe"), dict) else None
                return {"name": str(x.get("name") or p.stem), "n_prompts": x.get("n_prompts"),
                        "seeds": [r.get("seed") for r in x["runs"]], "max_tokens": x.get("max_tokens"),
                        "temperature": x.get("temperature"), "thinking": bool(x.get("thinking")), "match": x.get("match"),
                        "judge": bool(x.get("judge")), "labels": x.get("labels") or [],
                        "recipe_names": x.get("recipe_names"), "n_units": len((rec or {}).get("units") or []) if rec else 0,
                        "has_recipe": rec is not None, "has_prompts": isinstance(x.get("prompts"), list),
                        "counts": [r.get("counts") or {} for r in x["runs"]]}
            it = self._get(("behave", str(p)), [p], build)
            if it is not None:
                out.append({**it, "file": p.stem,
                            "updated": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(_mtime(p) or 0))})
        return out

    def chips_source(self, direction: str | None = None, contrast: str | None = None) -> dict:
        """CHiPS の方向と対照集合の要約(鍵のタブの「CHiPS で残った場面から作る」の既定に使う): 対照集合のパスと名前、A 側・B 側の
        質問の数、validate.match、positions の既定(before:<validate.match>、大文字と小文字のある文字を含めば (?i) を付ける)、A 側を
        system_a・recipe_a で作ったか、方向があるか。contrast を省くと方向を作った対照集合。モデルは使わない。"""
        from ..direction import load_contrast
        from ..keyed_from_behave import ignore_case
        ds = None
        if direction:
            if not re.fullmatch(r"[\w.\-]+", direction):
                raise GneError("BAD_ARGS", f"方向の名前 {direction!r} が不正です")
            try:
                ds = self.s.direction_set(direction)
            except (GneError, OSError, ValueError, KeyError):
                ds = None
        if contrast:
            path = self.s._contrast_file(contrast)
        elif ds is not None and ds.meta.get("source") and Path(str(ds.meta["source"])).exists():
            path = Path(str(ds.meta["source"]))
        else:
            raise GneError("BAD_ARGS", "対照集合がわかりません(方向を作った対照集合が見つからないので、対照集合を選んでください)")
        cs, val = load_contrast(path)
        return {"direction": direction, "direction_exists": ds is not None, "contrast": cs.name, "contrast_path": str(Path(path).resolve()),
                "n_a": len(cs.prompts("A")), "n_b": len(cs.prompts("B")), "match": val.match,
                "positions": ("before:" + ignore_case(val.match)) if val.match else None,
                "system_a": cs.system_a is not None or cs.recipe_a is not None,
                "same_sha": None if ds is None or not ds.meta.get("contrast_sha") else ds.meta.get("contrast_sha") == cs.sha}

    # --- CHANGE-07 G: 鍵つきの書き込み(direction ビューの「鍵」、recipe タブの keyed の鍵の選択) ----------------------------
    def keys_list(self) -> list[dict]:
        """<root>/keys/<model_id>/ の鍵の要約(Session.keys、パスなし)。ファイルの更新時刻が変わるまで覚えておく。"""
        d = self.s.store.key_dir(self.s.meta.model_id)
        ps = sorted(d.glob("*.npz"))
        return self._get(("keys", tuple(p.name for p in ps)), ps, self.s.keys)

    def key_one(self, name: str) -> dict:
        """鍵 1 つ: 要約(層ごとの kn・gain・q_rank、作成の条件)と、作成のときの記録(mode・作成に使った例での AUC・外した層・
        弱い層・dont_touch・返事の出どころ・比較用の鍵の本数)。モデルは使わない。"""
        from ..keyed import load_key
        if not re.fullmatch(r"[\w.][\w.\-]*", name or ""):
            raise GneError("BAD_ARGS", f"鍵の名前 {name!r} が不正です")
        p = self.s.store.key_dir(self.s.meta.model_id) / f"{name}.npz"
        if not p.exists():
            raise GneError("NOT_FOUND", f"鍵 {name} がありません", "direction ビューの「鍵」か gne direction key で作れます")

        def build():
            ks = load_key(self.s, name)
            info = ks.info or {}
            keep = ("mode", "positions_b", "q_energy", "q_max_rank", "q_max_samples", "pseudo", "pseudo_method", "seed", "contrast",
                    "replies", "dont_touch", "iv", "dropped", "weak", "q_rows", "build_auc")
            return {**ks.summary(), "model_id": ks.model_id, "info": {k: info[k] for k in keep if k in info}}
        return self._get(("key", name), [p], build)

    def key_causal_list(self) -> list[dict]:
        """保存した keyed の効く場所の結果(<root>/keys/<model_id>/causal/、gne direction key-causal)の要約(新しい順)。"""
        from ..keyed_causal import list_results
        return list_results(self.s)

    def key_causal_one(self, name: str) -> dict:
        """keyed の効く場所の第 1 段の結果 1 つ(候補 × α の行を含む)と、あれば第 2 段の結果(返事は除く)。モデルは使わない。"""
        from ..keyed_causal import causal_dir, with_candidates
        if not re.fullmatch(r"[\w.][\w.\-]*", name or ""):
            raise GneError("BAD_ARGS", f"名前 {name!r} が不正です")
        p = causal_dir(self.s) / f"{name}.json"
        if not p.exists():
            raise GneError("NOT_FOUND", f"key-causal の結果 {name} がありません", "鍵のタブの「効く層を探す」か gne direction key-causal で作れます")
        d = with_candidates(json.loads(p.read_text(encoding="utf-8")))
        v = causal_dir(self.s) / f"{name}.verify.json"
        if v.exists():
            x = json.loads(v.read_text(encoding="utf-8"))
            d["verify"] = {k: val for k, val in x.items() if k not in ("replies", "conditions", "dt_group")}
        return d

    def contrasts_list(self) -> list[dict]:
        """鍵を作る対照集合の候補: リポジトリの configs/contrast/*.yaml と、<root>/contrasts/*.yaml(UI や JSON から受け取った
        もの)。中身は YAML を読んで要約だけ(名前・質問の数・positions・dont_touch の群の名前・返事を持つか・mode)。
        mode は positions が before:<正規表現> なら same(推論時と同じ文脈の返事の位置で書き込みたい位置を作る)、それ以外は system。"""
        import yaml

        from ..store import CONFIGS
        out = []
        for src, d in (("configs", CONFIGS / "contrast"), ("root", self.s.store.contrast_dir())):
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.yaml")):
                def build(p=p):
                    try:
                        x = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                    except (OSError, ValueError, yaml.YAMLError):
                        return None
                    if not isinstance(x, dict):
                        return None
                    qs = [x.get(k) for k in ("user_prompts", "prompts_a", "prompts_b")]
                    n = max((len(q) for q in qs if isinstance(q, list)), default=None)
                    dts = x.get("dont_touch") if isinstance(x.get("dont_touch"), list) else []
                    pos = x.get("positions")
                    return {"name": str(x.get("name") or p.stem), "positions": None if pos is None else str(pos),
                            "positions_b": None if x.get("positions_b") is None else str(x["positions_b"]),
                            "n_prompts": n, "dont_touch": [str(t.get("name") or f"dt{i}") if isinstance(t, dict) else f"dt{i}"
                                                           for i, t in enumerate(dts)],
                            "replies": any(x.get(k) is not None for k in ("replies", "replies_a", "replies_b")),
                            "system_a": bool(x.get("system_a")), "recipe": x.get("recipe_a") is not None or x.get("recipe_b") is not None,
                            "mode": "same" if str(pos or "").startswith("before:") else "system"}
                it = self._get(("contrast", str(p)), [p], build)
                if it is not None:
                    label = f"configs/contrast/{p.name}" if src == "configs" else f"contrasts/{p.name}"
                    out.append({**it, "file": p.stem, "label": label, "src": src, "path": str(p.resolve())})
        return out

    # --- 方向とヘッドの一括(head_pipeline のジョブ、Session.heads_pipeline): direction ビューの「JSON から作る」 ----------
    def _pipeline_path(self, name: str) -> Path:
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"名前 {name!r} が不正です")
        return self.s.store.heads_dir(self.s.meta.model_id) / f"{name}.pipeline.json"

    def _pipeline(self, name: str, p: Path) -> dict:
        return self._get(("pipeline", name), [p], lambda: json.loads(p.read_text(encoding="utf-8")))

    def pipelines_list(self) -> list[dict]:
        """保存済みの一括の結果(新しい順): 名前・質問の数・推す組・目標・かかった時間・更新時刻。"""
        import time
        d = self.s.store.heads_dir(self.s.meta.model_id)
        out = []
        for p in sorted(d.glob("*.pipeline.json"), key=lambda q: -q.stat().st_mtime):
            name = p.name[:-len(".pipeline.json")]
            try:
                x = self._pipeline(name, p)
            except (OSError, ValueError):
                continue
            out.append({"name": name, "n_prompts": x.get("n_prompts"), "recommended": x.get("recommended"),
                        "target": x.get("target"), "seconds": x.get("seconds"),
                        "updated": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))})
        return out

    # --- 実地テスト(fieldtest のジョブ): eval ビュー -----------------------------------------------------------
    def fieldtests_list(self) -> list[dict]:
        from ..fieldtest import list_fieldtests
        return list_fieldtests(self.s)

    def fieldtest_one(self, name: str) -> dict:
        if not re.fullmatch(r"[\w.\-]+", name or "") or name.endswith(".replies"):
            raise GneError("BAD_ARGS", f"名前 {name!r} が不正です")
        p = self.s.store.fieldtest_dir() / f"{name}.json"
        if not p.exists():
            raise GneError("NOT_FOUND", f"実地テストの結果 {name} がありません")
        return json.loads(p.read_text(encoding="utf-8"))

    @staticmethod
    def pipeline_templates() -> list[dict]:
        """用途別の質問集のテンプレート(configs/pipeline/*.json): ファイル名・説明(about の ja / en)・中身(about を除く)。"""
        return UIData._templates("pipeline")

    @staticmethod
    def keyed_templates() -> list[dict]:
        """鍵つきの書き込みの対照集合のひな形(configs/keyed/*.json、鍵のタブの「ひな形」): pipeline_templates と同じ形。
        中身の keyed(UI の欄の既定と、「+ レシピ」の α)はそのまま残す(ジョブが対照集合に書くときに捨てる)。"""
        return UIData._templates("keyed")

    @staticmethod
    def fish_templates() -> list[dict]:
        """FiSH(計算で作るニューロン)の対照集合のひな形(configs/fish/*.json、FiSH のタブの「ひな形」): keyed_templates と同じ形。
        中身の fish(UI の欄の既定)はそのまま残す(ジョブが対照集合に書くときに捨てる)。"""
        return [{**x, "src": "configs"} for x in UIData._templates("fish")]

    def keyed_templates_all(self) -> list[dict]:
        """鍵のタブの「ひな形」の一覧: configs/keyed/ のひな形(src "configs"、order の順)の後に、<root>/keyed/ の JSON
        (gne direction key-from-behave などで作ったもの。src "root"、新しい順)。形は keyed_templates と同じ。"""
        out = [{**x, "src": "configs"} for x in self.keyed_templates()]
        d = self.s.store.root / "keyed"
        files = sorted(d.glob("*.json"), key=lambda q: -(_mtime(q) or 0.0)) if d.is_dir() else []
        return out + [{**x, "src": "root"} for x in self._read_templates(files)]

    @staticmethod
    def _templates(sub: str) -> list[dict]:
        from ..store import CONFIGS
        return sorted(UIData._read_templates(sorted((CONFIGS / sub).glob("*.json"))), key=lambda x: (x["order"], x["file"]))

    @staticmethod
    def _read_templates(files) -> list[dict]:
        """ひな形の JSON → {file, order, ja, en, spec(about を除いた中身)}。読めないファイルは飛ばす。"""
        out = []
        for p in files:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(d, dict):
                continue
            about = d.pop("about", None) or {}
            if not isinstance(about, dict):
                about = {}
            out.append({"file": p.name, "order": about.get("order", 99), "ja": about.get("ja") or {}, "en": about.get("en") or {},
                        "spec": d})
        return out

    def pipeline_one(self, name: str) -> dict:
        """一括の結果 1 件。入力に使った対照集合(<root>/contrasts/ に保存したもの)が読めれば spec として添える
        (UI の入力欄に戻して、設定を変えて流し直すため)。"""
        import time

        import yaml
        p = self._pipeline_path(name)
        if not p.exists():
            raise GneError("NOT_FOUND", f"一括の結果 {name} がありません", "direction ビューの「JSON から方向とヘッドを作る」で作れます")
        from ..causal import fill_most_reduced
        x = fill_most_reduced(json.loads(json.dumps(self._pipeline(name, p))))   # 前の版の結果にも「A 側が最も下がった」の印(写しに付ける)
        spec = None
        c = Path(str(x.get("contrast") or ""))
        try:
            if c.suffix in (".yaml", ".yml") and c.exists() and c.resolve().parent == self.s.store.contrast_dir().resolve():
                spec = yaml.safe_load(c.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            spec = None
        return {**x, "path": str(p), "spec": spec, "updated": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))}

    def pipeline_writes(self, name: str, top: int = 200) -> dict:
        """一括の部品の順位(<name>.writes.json、Session.heads_pipeline の書き込みの量の流れと Inkling 2 が書く)。上位 top 行と、
        確かめた部品の測った値(label で合わせる)。順位の無い結果(止めて選ぶ流れ)は rows が空。"""
        self._pipeline_path(name)                                  # 名前を確かめる
        p = self.s.store.heads_dir(self.s.meta.model_id) / f"{name}.writes.json"
        if not p.exists():
            return {"name": name, "rows": [], "n_rows_total": 0}
        d = self._get(("writes", name), [p], lambda: json.loads(p.read_text(encoding="utf-8")))
        ver = d.get("verify")
        vrows = ver.get("rows", []) if isinstance(ver, dict) else (ver or [])
        by = {r.get("label"): r for r in vrows}
        keep = ("label", "layer", "index", "kind", "expert", "score", "share", "sampled")
        out = []
        for i, r in enumerate((d.get("rows") or [])[:max(1, min(int(top), 2000))]):
            x = {k: r[k] for k in keep if k in r}
            x["rank"] = i + 1
            v = by.get(r.get("label"))
            if v is not None:
                x["verified"] = {k: v.get(k) for k in ("gap_drop", "causal", "b_side_delta", "drift_orth_b", "effect", "excluded")}
            out.append(x)
        return {"name": name, "rows": out, "n_rows_total": d.get("n_rows_total") or len(d.get("rows") or [])}

    def pipeline_remaining(self, name: str, row: str) -> dict:
        """一括の配分の表の 1 行(row = "s1" か部品の数の上限)で、A 側の質問ごとの射影の値と、目標を超えて残ったか
        (causal.remaining_rows)。質問の文は、一括が使った対照集合のファイルが読めれば添える。"""
        from ..causal import remaining_rows
        from ..reverse import ContrastSet
        p = self._pipeline_path(name)
        if not p.exists():
            raise GneError("NOT_FOUND", f"一括の結果 {name} がありません")
        x = self._pipeline(name, p)
        prompts = None
        c = Path(str(x.get("contrast") or ""))
        try:
            if c.is_file():
                cs = ContrastSet.load(c)
                if (x.get("allocate") or {}).get("contrast_sha") in (None, cs.sha):   # 流したあとに書き換えたファイルの文は添えない
                    prompts = cs.prompts("A")
        except Exception:  # noqa: BLE001  文を添えられないだけ(番号と値は返す)
            prompts = None
        return {**remaining_rows(x.get("allocate") or {}, row, prompts), "name": name, "has_text": prompts is not None}

    # --- 強さの候補(heads_candidates のジョブ、Session.heads_candidates): direction ビューの「強さの候補」 -------------
    def _candidates_name(self, name: str) -> str:
        """名前だけを受け付ける(Session.candidates_path はパスも受けるので、UI からはファイルの場所を指させない)。"""
        if not re.fullmatch(r"[\w.\-]+", name or ""):
            raise GneError("BAD_ARGS", f"候補の名前 {name!r} が不正です")
        if not (self.s.store.heads_dir(self.s.meta.model_id) / f"{name}.candidates.json").exists():
            raise GneError("NOT_FOUND", f"候補の結果 {name} がありません", "パイプラインの結果の「候補を作る」で作れます")
        return name

    def candidates_list(self) -> list[dict]:
        return self.s.candidates_list()

    def candidates_one(self, name: str) -> dict:
        """候補の結果(集計した後なら scores・best も)と、いま付いている点の数(n_scored)。"""
        p = self.s.candidates_path(self._candidates_name(name))
        d = json.loads(p.read_text(encoding="utf-8"))
        sp = Path((d.get("judge") or {}).get("scores") or "")
        n = len(self.s._read_scores(sp)) if sp.name and sp.exists() else 0
        return {**d, "path": str(p), "n_scored": n}

    def candidates_blind(self, name: str) -> dict:
        """名前を伏せた採点の項目(番号・質問・返事)と、いま付いている点、採点基準。どの候補かは返さない。"""
        return self.s.candidates_blind(self._candidates_name(name))

    def candidates_score(self, name: str, scores) -> dict:
        """点({番号: [P, C]} か「番号 P C」の行)を採点のファイルに足して集計し直す。同時に来ても書き込みは 1 つずつ。"""
        if not isinstance(scores, dict | str):
            raise GneError("BAD_ARGS", "scores は {番号: [P, C]} か「番号 P C」の行です")
        if isinstance(scores, dict) and not all(isinstance(v, list | tuple) and len(v) == 2 for v in scores.values()):
            raise GneError("BAD_ARGS", "scores の値は [P, C] です")
        name = self._candidates_name(name)
        with self._guard_scores:
            d = self.s.heads_candidates_tally(name, scores=scores)
        return {**d, "n_scored": len(self.s._read_scores(Path(d["judge"]["scores"])))}

    # --- 検索(header): 当たったトークンと、その lens の中での順位を添えて、強い順に --------------------------------
    def search(self, q: str, *, mode: str = "lens", limit: int = 500) -> dict:
        qq = q.casefold().strip()
        if not qq:
            raise GneError("BAD_ARGS", "検索語が空です")
        if mode not in ("lens", "words", "name"):
            raise GneError("BAD_ARGS", "mode は lens / words / name です")
        hits: dict[tuple[int, int], dict] = {}

        def add(L, n, where, pos, token, score):
            h = hits.setdefault((L, n), {"layer": L, "neuron": n, "where": [], "best": None})
            h["where"].append(where)
            if h["best"] is None or score < h["best"]["score"]:
                h["best"] = {"where": where, "pos": pos, "token": token, "score": score}

        if mode == "lens":
            voc = self.vocab_text()
            match = np.array([i for i, t in enumerate(voc) if qq in t.casefold()], dtype=np.int64)
            for L in range(self.s.meta.n_layer):
                sl, ll = self.steer_lens(L), self.logit_lens(L)
                lists = []
                if sl is not None:
                    lists += [("steer+", sl.up_ids, None, sl.done, 0), ("steer−", sl.down_ids, None, sl.done, 100)]
                if ll is not None:
                    lists += [("logit+", ll.up_ids, ll.neurons, None, 10), ("logit−", ll.down_ids, ll.neurons, None, 110)]
                for where, ids, neurons, done, base in lists:
                    m = np.isin(ids, match)
                    if done is not None:
                        m &= done[:, None]
                    for row in np.nonzero(m.any(axis=1))[0]:
                        pos = int(np.argmax(m[row]))
                        n = int(neurons[row]) if neurons is not None else int(row)
                        add(L, n, where, pos + 1, voc[int(ids[row, pos])], base + pos)   # 押す側(+)・steer・上位ほど強い
        elif mode == "words":
            for L in range(self.s.meta.n_layer):
                for r in self.runs(L):
                    for u in r["units"]:
                        if u["kind"] != "neuron":
                            continue
                        for i, (w, _c, z) in enumerate(u["words"][:20]):
                            if qq in str(w).casefold():
                                add(L, int(u["neuron"]), f"sweep:{r['run']}", i + 1, w, -float(z))
                                break
        else:
            for k, v in self.names().items():
                if qq in v.casefold() and ":H" not in k:              # 一覧はニューロンだけ(ヘッドは HEAD パネル)
                    L, n = (int(x) for x in k.split(":"))
                    add(L, n, "name", None, v, 0)
        rows = sorted(hits.values(), key=lambda h: (h["best"]["score"], h["layer"], h["neuron"]))
        for h in rows:
            h["where"] = sorted(set(h["where"]))
            h["best"].pop("score")
        return {"q": q, "mode": mode, "n_hits": len(rows), "hits": rows[:limit]}

    # --- layers ビュー(§6): 層ごとの要約 ---------------------------------------------------------------------
    def profile(self) -> dict:
        m = self.s.meta
        resid = self.s.resid_stats()
        dirs = [name for name, _ in _directions(self.s)]
        dir_layers = {name: {int(x) for x in np.load(p)["layers"]} for name, p in _directions(self.s)}
        # 逆引きの閾値はマップの cos overlay の既定と同じ「全層の |cos| の 99.9% 点」(F40)
        thr = {}
        for name in dirs:
            allc = [np.abs(self.cos(name, L)) for L in sorted(dir_layers[name]) if 0 <= L < m.n_layer]
            allc = [c for c in allc if c is not None]
            thr[name] = float(np.quantile(np.concatenate(allc), 0.999, method="lower")) if allc else None
        layers = []
        for L in range(m.n_layer):
            row: dict = {"layer": L, "rho": None, "sweep": None, "steer_kl": None, "repeat": None, "directions": {},
                         "coverage": {}}
            if resid is not None and L in resid.layers:
                i = int(np.nonzero(resid.layers == L)[0][0])
                row["rho"] = [float(resid.p10[i]), float(resid.p50[i]), float(resid.p90[i])]
            r = self._run(L, None)
            if r is not None:
                neu = [u for u in r["units"] if u["kind"] == "neuron"]
                ctrl = [u for u in r["units"] if u["kind"] == "random"]
                k95 = sum((u["null_pct"] or 0) >= 0.95 for u in neu)
                row["sweep"] = {"run": r["run"], "n": len(neu), "n_null95": int(k95),
                                "frac_null95": k95 / len(neu) if neu else None}

                def d4(us):
                    x = [u.get("dose", {}).get("+0.8", {}).get("distinct4") for u in us]
                    x = [y for y in x if y is not None]
                    return float(np.median(x)) if x else None
                row["repeat"] = {"neuron": d4(neu), "random": d4(ctrl)}
            sl = self.steer_lens(L)
            if sl is not None and sl.done.any():
                kp, kn = sl.kl_pos[sl.done], sl.kl_neg[sl.done]
                row["steer_kl"] = {"pos": [float(np.median(kp)), float(np.percentile(kp, 90))],
                                   "neg": [float(np.median(kn)), float(np.percentile(kn, 90))], "n": int(sl.done.sum())}
            for name in dirs:
                if L not in dir_layers[name]:
                    continue
                c = np.abs(self.cos(name, L))
                top = np.sort(c)[-max(1, c.size // 100):]
                row["directions"][name] = {"top1_mean": float(top.mean()), "max": float(c.max()),
                                           "n_above": int((c >= thr[name]).sum()), "thr": thr[name]}
            lp, sp = _lens_paths(self.s, L)
            row["coverage"] = {"sweep": r is not None, "steer_lens": sp.exists(), "logit_lens": lp.exists(),
                               "act_stats": self.s.store.act_path(m.model_id, L).exists(),
                               "directions": sorted(row["directions"])}
            layers.append(row)
        return {"layers": layers, "directions": dirs}


def _cell(r: dict) -> dict:
    return {"dose": r["dose"], "rel_push": r.get("rel_push"), "text": r["text"], "finish": r.get("finish"),
            "n_gen": r.get("n_gen")}


def _examples(mine: list[dict], base: dict[str, dict], prompts: dict[str, str]) -> dict:
    """Examples の格子(§5.2)。列 = ベースライン + 2 つ以上のプロンプトで共有される dose(昇順)。
    そのプロンプトにしかない dose(free × +3 など)は行ごとの extra に入れる(空の列をまたいで表示)。"""
    by_dose: dict[float, set[str]] = {}
    for r in mine:
        by_dose.setdefault(float(r["dose"]), set()).add(r["prompt"])
    shared = sorted(d for d, ps in by_dose.items() if len(ps) >= 2)
    order = list(prompts) or sorted({r["prompt"] for r in mine})
    rows = []
    for p in order:
        rs = [r for r in mine if r["prompt"] == p]
        if not rs and p not in base:
            continue
        b = base.get(p)
        rows.append({"prompt": p, "text": prompts.get(p, p),
                     "baseline": {"text": b["text"], "finish": b.get("finish"), "n_gen": b.get("n_gen")} if b else None,
                     "cells": {f"{float(r['dose']):+g}": _cell(r) for r in rs if float(r["dose"]) in shared},
                     "extra": [_cell(r) for r in sorted(rs, key=lambda r: r["dose"]) if float(r["dose"]) not in shared]})
    rel = {}
    for r in mine:
        rel.setdefault(f"{float(r['dose']):+g}", r.get("rel_push"))
    return {"columns": [{"dose": f"{d:+g}", "rel_push": rel.get(f"{d:+g}")} for d in shared], "rows": rows}
