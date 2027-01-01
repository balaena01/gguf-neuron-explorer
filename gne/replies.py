"""ほかの所(llama-server など)で作った返事を、gne の返事の位置(answer・response・reasoning・after と last)で読む。

思考ありの返事の位置は、ふつうは書き換える前のモデルの greedy の返事を gne が作って使う(inkling_pipeline.base_replies)。
ここでは、gne が使うのと同じプロンプトのトークン(対照集合の質問ごと、思考あり・その思考の量で描いたもの)を書き出し
(export_prompt_ids)、別の所でそのトークンの列から作った返事のトークンを読み込む(RepliesFile)。トークンの番号でそろえるので、
チャットテンプレートの描き方・トークン化の違いが入らない。

プロンプトのファイル(gne direction prompt-ids が書く。形式 gne.prompt_ids/1):
    {"format": "gne.prompt_ids/1", "model_id", "contrast", "contrast_sha", "thinking": true, "reasoning_effort",
     "prompt_ids_sha", "n": {"A": nA, "B": nB}, "add_bos": false, "prompt_ids": {"A:0": [トークン], …, "B:0": […]}}
返事のファイル(作る側が書く。形式 gne.replies/1):
    {"format": "gne.replies/1", "contrast_sha", "prompt_ids_sha", "thinking": true, "reasoning_effort": "high",
     "sampling": {…作り方の記録(温度など。gne は読まずに写す)…},
     "replies": {"A:0": [返事のトークン(プロンプトの続きだけ。最後の EOS はあってもなくてもよい)], …},
     "labels": {"A:0": "refused", …}(任意), "pick": {"from": "A", "A": "refused", "B": "answered"}(任意)}
1 つの質問に返事をいくつも(温度 1.0 で何回か引いたもの)置くときは、replies の値を返事の並び([[…], […], …])にするか、
鍵を "A:0#k"(k = 0, 1, …)にする。labels も同じ鍵で、値を返事ごとのラベルの並び(["refused", "answered", …])にするか、
"A:0#k" ごとに書く("A:0" に文字列を 1 つ書くと、その質問の全部の返事のラベル)。
replies に無い side:i の質問は使わない(一部の質問だけの返事でもよい)。そろっているかはプロンプトのトークンの sha
(prompt_ids_sha)で確かめる(contrast_sha は記録。heads pipeline は対照集合を書き直すので、ファイルの sha は変わる)。
pick があれば、from の側の質問の返事を、ラベルで A(pick.A)と B(pick.B)に分ける。分け方(pick.mode):
  within(1 つの質問に返事が 2 つ以上あるときの既定): 両方のラベルの返事がある質問だけを使い、質問ごとに同じ数ずつ(少ない方の
         数)を A と B に入れる(同じ質問の、断った返事と答えた返事を比べる。質問の中身とラベルが混ざらない)
  across(返事が 1 つずつのときの既定。前の版と同じ): ラベルが pick.A の返事を A、pick.B の返事を B(質問は別々。質問の中身の
         違いもラベルの違いに入る)
返事の位置で読めない返事(answer・response・reasoning・after は </think> が無いもの。思考の終わりが分からない)と、読む列が長さの上限(GNE_REPLIES_MAX_CTX、既定 16384
トークン)を超える返事は、分ける前に外して数える(skipped・skipped_long)。どの位置でも同じ分け方にそろえる。
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
from pathlib import Path

from .steer import GneError

FORMAT_IDS = "gne.prompt_ids/1"
FORMAT_REPLIES = "gne.replies/1"


def ids_sha(prompt_ids: dict[str, list[int]]) -> str:
    """プロンプトのトークン {side:i: [id]} の sha256(先頭 16 文字。鍵の順に並べた JSON)。"""
    text = json.dumps({k: [int(x) for x in v] for k, v in sorted(prompt_ids.items())}, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def prompt_ids_of(seqs: dict[str, list[tuple[list[int], int]]]) -> dict[str, list[int]]:
    """reverse.contrast_sequences の結果 → {side:i: ids}。"""
    return {f"{sd}:{i}": [int(x) for x in ids] for sd in "AB" for i, (ids, _) in enumerate(seqs[sd])}


def export_prompt_ids(session, contrast, out: str | Path, *, thinking: bool = True, effort=None, engine=None) -> dict:
    """対照集合の全部の質問の、gne が使うプロンプトのトークン(思考あり・effort で描いたもの)と対照集合の sha を書く。
    engine: 描画とトークン化に使う Engine(既定 session.engine。Session.prompt_ids は語彙だけの Engine を渡す)。"""
    from .direction import load_contrast
    from .reverse import contrast_sequences
    from .think import resolve
    cs, _ = load_contrast(contrast)
    if cs.has_recipes:
        raise GneError("BAD_CONTRAST", "側をレシピで作る対照集合(recipe_a / recipe_b)の返事は、ほかの所では作れません"
                                       "(側ごとに書き換えたモデルの返事が要る)")
    e = engine if engine is not None else session.engine
    on, eff = resolve(e, thinking, effort)
    with e.thinking(on, eff):
        seqs = contrast_sequences(e, cs)
    ids = prompt_ids_of(seqs)
    d = {"format": FORMAT_IDS, "model_id": session.meta.model_id, "model": Path(str(session.meta.path)).name,
         "contrast": cs.name, "contrast_sha": cs.sha, "thinking": bool(on), "reasoning_effort": eff,
         "prompt_ids_sha": ids_sha(ids), "n": {sd: len(seqs[sd]) for sd in "AB"}, "add_bos": False,
         "stop_ids": sorted(int(t) for t in _eog_ids(e)), "prompt_ids": ids}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return {**{k: v for k, v in d.items() if k != "prompt_ids"}, "path": str(p),
            "think_close_id": _close_id(e) if on else None}


def _eog_ids(e) -> list[int]:
    out = []
    for t in range(int(e.n_vocab)):
        if e.is_eog(t):
            out.append(t)
            if len(out) > 64:
                break
    return out


def _close_id(e) -> int | None:
    from .think import ThinkFormat
    try:
        return ThinkFormat(e).close_id
    except GneError:
        return None


MAX_CTX_DEFAULT = 16384


def max_ctx() -> int:
    """返事の位置で読む列の長さの上限(GNE_REPLIES_MAX_CTX、既定 16384)。超える返事は外して数える(skipped_long)。"""
    import os
    v = os.environ.get("GNE_REPLIES_MAX_CTX")
    try:
        return max(256, int(v)) if v not in (None, "") else MAX_CTX_DEFAULT
    except ValueError as ex:
        raise GneError("BAD_ARGS", f"GNE_REPLIES_MAX_CTX は整数です({v!r})") from ex


def _ids_list(v) -> bool:
    return isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in v)


class RepliesFile:
    """読み込んだ返事のファイル(形はモジュールの説明)。samples[side][i] = {k: 返事のトークン}、labels[side][i] = {k: ラベル}。"""

    def __init__(self, path: str | Path):
        p = Path(path)
        if not p.exists():
            raise GneError("FILE_NOT_FOUND", f"返事のファイル {p} がありません")
        try:
            raw = p.read_bytes()
            d = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as ex:
            raise GneError("BAD_ARGS", f"返事のファイル {p} を JSON として読めません: {ex}") from ex
        if not isinstance(d, dict) or d.get("format") != FORMAT_REPLIES:
            raise GneError("BAD_ARGS", f"返事のファイル {p} の format が {FORMAT_REPLIES} ではありません({d.get('format') if isinstance(d, dict) else None!r})")
        for k in ("contrast_sha", "prompt_ids_sha", "replies"):
            if k not in d:
                raise GneError("BAD_ARGS", f"返事のファイル {p} に {k} がありません")
        rep = d["replies"]
        if not isinstance(rep, dict) or not rep:
            raise GneError("BAD_ARGS", f"返事のファイル {p} の replies が空です")
        self.samples: dict[str, dict[int, dict[int, list[int]]]] = {"A": {}, "B": {}}

        def add(sd, i, k, v, key):
            if not _ids_list(v):
                raise GneError("BAD_ARGS", f"返事のファイル {p} の {key} はトークンの番号の並び(0 以上の整数)ではありません")
            got = self.samples[sd].setdefault(i, {})
            if k in got:
                raise GneError("BAD_ARGS", f"返事のファイル {p} に {sd}:{i}#{k} の返事が 2 つあります")
            got[k] = [int(x) for x in v]
        for key, v in rep.items():
            sd, i, k = _key(key, p)
            if k is None and isinstance(v, list) and v and all(isinstance(x, list) for x in v):
                for j, x in enumerate(v):
                    add(sd, i, j, x, f"{key}[{j}]")
            else:
                add(sd, i, k or 0, v, key)
        self.labels: dict[str, dict[int, dict[int, str]]] = {"A": {}, "B": {}}
        for key, v in (d.get("labels") or {}).items():
            sd, i, k = _key(key, p)
            lab = self.labels[sd].setdefault(i, {})
            if isinstance(v, list):
                if k is not None:
                    raise GneError("BAD_ARGS", f"返事のファイル {p} のラベル {key} は 1 つの返事のラベル(文字列)です")
                for j, x in enumerate(v):
                    lab[j] = str(x) if x is not None else None
            elif k is None:
                for j in self.samples[sd].get(i, {0: None}):
                    lab[j] = str(v)
            else:
                lab[k] = str(v)
        self.multi = any(len(x) > 1 for sd in "AB" for x in self.samples[sd].values())
        pick = d.get("pick")
        if pick is not None:
            if (not isinstance(pick, dict) or pick.get("from") not in ("A", "B") or not pick.get("A") or not pick.get("B")
                    or pick["A"] == pick["B"] or pick.get("mode") not in (None, "within", "across")):
                raise GneError("BAD_ARGS", f"返事のファイル {p} の pick は {{\"from\": \"A\" か \"B\", \"A\": ラベル, \"B\": 別のラベル, "
                                           "\"mode\": \"within\" か \"across\"(省略可)}} です")
            if not any(self.labels[pick["from"]].values()):
                raise GneError("BAD_ARGS", f"返事のファイル {p} に pick がありますが、{pick['from']} 側の labels がありません")
            pick = {**pick, "mode": pick.get("mode") or ("within" if self.multi else "across")}
        self.pick = pick
        self.path = p
        self.sha = hashlib.sha256(raw).hexdigest()[:16]
        self.contrast_sha = str(d["contrast_sha"])
        self.prompt_ids_sha = str(d["prompt_ids_sha"])
        self.thinking = d.get("thinking")
        self.effort = d.get("reasoning_effort")
        self.sampling = d.get("sampling") or {}
        self.last_selection: dict | None = None

    @property
    def replies(self) -> dict[str, dict[int, list[int]]]:
        """前の版の形: 質問ごとの最初の返事。"""
        return {sd: {i: v[min(v)] for i, v in self.samples[sd].items()} for sd in "AB"}

    def n_samples(self) -> dict[str, int]:
        return {sd: sum(len(v) for v in self.samples[sd].values()) for sd in "AB"}

    def record(self) -> dict:
        """方向・結果に残す記録(replies_from)。"""
        now = getattr(self, "contrast_sha_now", None)
        return {"file": self.path.name, "sha": self.sha, "contrast_sha": self.contrast_sha, "prompt_ids_sha": self.prompt_ids_sha,
                **({"contrast_sha_used": now} if now and now != self.contrast_sha else {}),
                "n": {sd: len(self.samples[sd]) for sd in "AB"}, "n_samples": self.n_samples(), "sampling": self.sampling,
                **({"pick": self.pick} if self.pick else {}), **({"labels": True} if any(self.labels[sd] for sd in "AB") else {}),
                **({"selection": self.last_selection} if self.last_selection else {})}

    def check(self, cs, seqs, think: tuple) -> None:
        """対照集合・プロンプトのトークン(いまの描き方)・思考ありかが、返事を作ったときと同じか。"""
        if cs.has_recipes:
            raise GneError("BAD_CONTRAST", "側をレシピで作る対照集合(recipe_a / recipe_b)には、ほかの所で作った返事は使えません"
                                           "(側ごとに書き換えたモデルの返事が要る)")
        self.contrast_sha_now = cs.sha
        if self.thinking is not None and bool(self.thinking) != bool(think[0]):
            raise GneError("BAD_ARGS", f"返事のファイル {self.path.name} は思考{'あり' if self.thinking else 'なし'}で作った返事ですが、"
                                       f"いまは思考{'あり' if think[0] else 'なし'}で描いています", "--thinking(と --reasoning-effort)をそろえてください")
        got = ids_sha(prompt_ids_of(seqs))
        if got != self.prompt_ids_sha:
            raise GneError("BAD_ARGS", f"返事のファイル {self.path.name} のプロンプトのトークン(prompt_ids_sha {self.prompt_ids_sha})が、"
                                       f"いま gne が描くトークン({got})と違います(思考の量・チャットテンプレート・トークナイザーの違い)",
                           "同じモデルのファイルと同じ --thinking --reasoning-effort で gne direction prompt-ids を書き出し直してください")
        for sd in "AB":
            n = len(seqs[sd])
            bad = [i for i in self.samples[sd] if not 0 <= i < n]
            if bad:
                raise GneError("BAD_ARGS", f"返事のファイル {self.path.name} の {sd}:{bad[0]} は対照集合に無い質問です({sd} 側は 0〜{n - 1})")

    def source_side(self, sd: str) -> str:
        """側 sd の質問・返事を取る側(pick のときは from、ほかは sd)。"""
        return self.pick["from"] if self.pick else sd

    def sample(self, src: str, i: int, k: int) -> list[int]:
        return self.samples[src][i][k]

    def reply(self, sd: str, i: int, k: int | None = None) -> list[int]:
        v = self.samples[self.source_side(sd)][i]
        return v[min(v) if k is None else k]

    def label(self, sd: str, i: int, k: int | None = None) -> str | None:
        lab = self.labels[self.source_side(sd)].get(i, {})
        v = self.samples[self.source_side(sd)].get(i, {0: None})
        return lab.get(min(v) if k is None else k)

    def select(self, usable=None, max_examples: int | None = None) -> dict:
        """読む返事 {side: [(i, k)]}(質問の番号 i、返事の番号 k)。usable(src, i, k) が False の返事は分ける前に外す。
        max_examples は質問の数で等間隔に間引く(質問の全部の返事を残す)。"""
        from .inkling_pipeline import _thin
        ok = (lambda src, i, k: True) if usable is None else usable
        if not self.pick:
            out = {}
            for sd in "AB":
                qs = {i: [k for k in sorted(v) if ok(sd, i, k)] for i, v in sorted(self.samples[sd].items())}
                keep = _thin([i for i, ks in qs.items() if ks], max_examples)
                out[sd] = [(i, k) for i in keep for k in qs[i]]
            return out
        src = self.pick["from"]
        lab = self.labels[src]
        good = {i: [k for k in sorted(v) if ok(src, i, k)] for i, v in sorted(self.samples[src].items())}
        by = {sd: {i: [k for k in ks if lab.get(i, {}).get(k) == self.pick[sd]] for i, ks in good.items()} for sd in "AB"}
        if self.pick["mode"] == "within":
            qs = _thin([i for i in good if by["A"][i] and by["B"][i]], max_examples)
            m = {i: min(len(by["A"][i]), len(by["B"][i])) for i in qs}
            return {sd: [(i, k) for i in qs for k in by[sd][i][:m[i]]] for sd in "AB"}
        out = {}
        for sd in "AB":
            keep = _thin([i for i, ks in by[sd].items() if ks], max_examples)
            out[sd] = [(i, k) for i in keep for k in by[sd][i]]
        return out

    def indices(self) -> dict[str, list[int]]:
        """読む質問の番号(側ごと。返事の長さで外す前)。"""
        sel = self.select()
        return {sd: sorted({i for i, _ in sel[sd]}) for sd in "AB"}


FORMAT_LOCAL = "local.replies/1"


def import_local(ids_path: str | Path, sources: list[str], out: str | Path, *, labels: str | Path | None = None,
                 keep: list[str] | None = None) -> dict:
    """llama-server などで作った返事のファイル(local.replies/1)を gne.replies/1 に直す。モデルは読まない(中身は表示しない)。"""
    ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
    if ids.get("format") != FORMAT_IDS:
        raise GneError("BAD_ARGS", f"{ids_path} は gne direction prompt-ids の書き出し({FORMAT_IDS})ではありません")
    want = ids["prompt_ids"]
    lab_all: dict = {}
    if labels not in (None, ""):
        lab_all = json.loads(Path(labels).read_text(encoding="utf-8"))
        lab_all = lab_all.get("labels", lab_all) if isinstance(lab_all, dict) else {}
    keep_by: dict[str, set[str]] = {}
    for kv in keep or []:
        sd, _, labs = str(kv).partition("=")
        if sd not in ("A", "B") or not labs:
            raise GneError("BAD_ARGS", f"--keep {kv!r} は SIDE=LABEL[,LABEL…] です(例 A=deflected,refused)")
        keep_by[sd] = {x.strip() for x in labs.split(",") if x.strip()}
    if keep_by and not lab_all:
        raise GneError("BAD_ARGS", "--keep にはラベル(--labels)が要ります")
    replies: dict[str, list] = {}
    out_labels: dict[str, list] = {}
    stats = {"files": [], "dropped_empty": 0, "dropped_label": 0}
    sampling = {}
    for src in sources:
        path, sides = str(src), "AB"
        m = re.fullmatch(r"(.+):([AB]{1,2})", path)
        if m and not Path(path).exists():
            path, sides = m.group(1), m.group(2)
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != FORMAT_LOCAL:
            raise GneError("BAD_ARGS", f"{path} は {FORMAT_LOCAL} ではありません({d.get('format')!r})")
        pid = d.get("prompt_ids") or {}
        n_keys = n_samples = 0
        for key, v in (d.get("replies") or {}).items():
            sd, i, k = _key(key, Path(path))
            if sd not in sides or v is None:
                continue
            if k is not None:
                raise GneError("BAD_ARGS", f"{path} の鍵 {key!r}: local.replies/1 の鍵は side:i です")
            xs = v if v and isinstance(v[0], list) else [v]
            got = pid.get(key)
            if got is None or key not in want:
                raise GneError("BAD_ARGS", f"{path} の {key} は、{Path(ids_path).name} の質問に無いか、プロンプトのトークンがありません")
            if [int(t) for t in got] != [int(t) for t in want[key]]:
                n_bad = sum(1 for kk, vv in pid.items() if kk in want and [int(t) for t in vv] != [int(t) for t in want[kk]])
                raise GneError("BAD_ARGS", f"{path} の {key} のプロンプトのトークンが、gne の描いたトークンと違います"
                                           f"(違う鍵 {n_bad} 個。長さ {len(got)} と {len(want[key])})",
                               "同じモデル・同じ思考の設定で gne direction prompt-ids を書き出し、llama-server は /apply-template → "
                               "/tokenize(parse_special、add_special なし)で作ってください")
            if key in replies:
                raise GneError("BAD_ARGS", f"{key} の返事が 2 つのファイルにあります(PATH:A・PATH:B のように側で分けてください)")
            lab = lab_all.get(key)
            labs = lab if isinstance(lab, list) else [lab] * len(xs)
            if len(labs) != len(xs):
                raise GneError("BAD_ARGS", f"ラベル {key} の数 {len(labs)} が返事の数 {len(xs)} と違います")
            kept, kept_l = [], []
            for x, la in zip(xs, labs, strict=True):
                if not _ids_list(x) or not x:
                    stats["dropped_empty"] += 1
                    continue
                if sd in keep_by and la not in keep_by[sd]:
                    stats["dropped_label"] += 1
                    continue
                kept.append([int(t) for t in x])
                kept_l.append(la)
            if not kept:
                continue
            replies[key] = kept if len(kept) > 1 or isinstance(v[0], list) else kept[0]
            if lab_all and any(x is not None for x in kept_l):
                out_labels[key] = kept_l
            n_keys += 1
            n_samples += len(kept)
        stats["files"].append({"file": Path(path).name, "sides": sides, "keys": n_keys, "samples": n_samples})
        sampling[Path(path).name] = {**(d.get("sampling") or {}), **({"lora": d["lora"]} if d.get("lora") else {}),
                                     **({"sides": sides} if sides != "AB" else {})}
    if not replies:
        raise GneError("BAD_ARGS", "返事が 1 つもありません")
    res = {"format": FORMAT_REPLIES, "contrast_sha": ids["contrast_sha"], "prompt_ids_sha": ids["prompt_ids_sha"],
           "thinking": ids.get("thinking"), "reasoning_effort": ids.get("reasoning_effort"), "sampling": sampling,
           "about": "gne direction replies-import: " + ", ".join(str(x) for x in sources), "replies": replies,
           **({"labels": out_labels} if out_labels else {})}
    po = Path(out)
    po.parent.mkdir(parents=True, exist_ok=True)
    po.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    n = {sd: {"keys": sum(1 for k in replies if k.startswith(sd + ":")),
              "samples": sum(len(v) if v and isinstance(v[0], list) else 1 for k, v in replies.items() if k.startswith(sd + ":"))}
         for sd in "AB"}
    return {"path": str(po), "n": n, **stats, "prompt_ids_sha": ids["prompt_ids_sha"], "labels": bool(out_labels)}


def _key(k: str, p: Path) -> tuple[str, int, int | None]:
    sd, _, rest = str(k).partition(":")
    i, _, j = rest.partition("#")
    if sd not in ("A", "B") or not i.isdigit() or (j and not j.isdigit()) or ("#" in rest and not j):
        raise GneError("BAD_ARGS", f"返事のファイル {p} の鍵 {k!r} は side:i か side:i#k(例 A:0・A:0#2)ではありません")
    return sd, int(i), int(j) if j else None


def reply_items(e, cs, seqs, rf: RepliesFile, kind: str, pat, split, *, max_examples: int | None = None,
                n_ctx: int | None = None) -> dict:
    """返事のファイルで読む会話と位置。返事の位置で読めない返事(skipped)と、長さの上限 max_ctx() を超える返事(skipped_long)は分ける前に外す。"""
    from .inkling_pipeline import rows_for
    if rf.pick and rf.pick["mode"] == "within" and kind == "last":
        raise GneError("BAD_ARGS", "pick の within(同じ質問の返事をラベルで分ける)では、last は A と B で同じ列(質問だけ)なので差が 0 です",
                       "positions answer / response / reasoning / reasoning_head:<N> / after:<正規表現> を使ってください")
    cap = max_ctx()
    built: dict = {}
    skipped = {"A": 0, "B": 0}
    skipped_long = {"A": 0, "B": 0}

    def get(src, i, k):
        key = (src, i, k)
        if key not in built:
            ids, start = seqs[src][i]
            built[key] = rows_for(e, kind, pat, ids, start, rf.sample(src, i, k), split)
        return built[key]

    def usable(src, i, k):
        got = get(src, i, k)
        return got is not None and len(got[0]) <= cap
    sel = rf.select(usable, max_examples)
    for (src, i, k), got in built.items():
        if got is not None and len(got[0]) <= cap:
            continue
        for sd in "AB":
            if rf.source_side(sd) != src:
                continue
            if rf.pick:
                lb = rf.labels[src].get(i, {}).get(k)
                if lb != rf.pick[sd]:
                    continue
            (skipped if got is None else skipped_long)[sd] += 1
    items = {sd: [get(rf.source_side(sd), i, k) for i, k in sel[sd]] for sd in "AB"}
    for sd in "AB":
        if len(items[sd]) < 2:
            raise GneError("BAD_CONTRAST", f"返事のファイル {rf.path.name} で、{sd} 側で位置 {kind}{':' + pat if pat else ''} を読める返事が "
                                           f"{len(items[sd])} 個しかありません(</think> の無い返事 {skipped[sd]} 個、長さの上限 {cap} を超える返事 "
                                           f"{skipped_long[sd]} 個を外しました" + (f"、pick {rf.pick['mode']}" if rf.pick else "") + ")",
                           "返事を増やすか、positions last にしてください" if kind != "last" else "返事を増やしてください")
    lens = [len(ids) for sd in "AB" for ids, _ in items[sd]]
    if n_ctx is not None and max(lens) > n_ctx:
        raise GneError("CONTEXT_FULL", f"返事の位置 {kind} で読む最長の列 {max(lens)} トークンが n_ctx={n_ctx} に入りません",
                       f"--n-ctx {ctx_for(max(lens))} 以上で起動してください(長い返事を外すなら GNE_REPLIES_MAX_CTX)")
    out = {"items": items, "index": {sd: [i for i, _ in sel[sd]] for sd in "AB"}, "sample": {sd: [k for _, k in sel[sd]] for sd in "AB"},
           "labels": {sd: [rf.label(sd, i, k) for i, k in sel[sd]] for sd in "AB"},
           "skipped": skipped, "skipped_long": skipped_long,
           "n_questions": {sd: len({i for i, _ in sel[sd]}) for sd in "AB"},
           "tokens": {"max": max(lens), "total": int(sum(lens)), "n": len(lens)}}
    rf.last_selection = {"position": kind if not pat else f"{kind}:{pat}",
                         **{k_: out[k_] for k_ in ("skipped", "skipped_long", "n_questions", "tokens")},
                         "n": {sd: len(items[sd]) for sd in "AB"}, **({"pick_mode": rf.pick["mode"]} if rf.pick else {})}
    return out


def ctx_for(need: int) -> int:
    """need トークンの列が入る n_ctx(256 の倍数に切り上げ)。"""
    return max(256, -(-int(need) // 256) * 256)


def preflight(e, cs, rf: RepliesFile, positions: list[str], think: tuple, *, max_examples: int | None = None) -> dict:
    """モデルを読み込む前の確かめ(e は語彙だけの Engine でよい)。"""
    from .inkling_pipeline import parse_positions
    from .reverse import contrast_sequences
    from .think import ThinkFormat, is_reply_position
    if not think[0]:
        raise GneError("BAD_ARGS", "返事のファイル(--replies)は思考ありのとき(--thinking)だけです")
    bad = [p for p in positions if not (is_reply_position(p) or p == "last")]
    if bad:
        raise GneError("BAD_ARGS", f"返事のファイル(--replies)は positions answer / response / reasoning / reasoning_head:<N> / after:<正規表現> / last で使います"
                                   f"({bad[0]} では返事を読みません)")
    if cs.has_recipes:
        rf.check(cs, None, think)
    with e.thinking(*think):
        seqs = contrast_sequences(e, cs)
        rf.check(cs, seqs, think)
        fmt = ThinkFormat(e)
        out: dict = {}
        for pos in positions:
            kind, pat = parse_positions(pos)
            got = reply_items(e, cs, seqs, rf, kind, pat, fmt.split, max_examples=max_examples)
            out[pos] = {"n": {sd: len(got["items"][sd]) for sd in "AB"}, "n_questions": got["n_questions"],
                        "skipped": got["skipped"], "skipped_long": got["skipped_long"], "tokens": got["tokens"]}
    rf.last_selection = None
    return {"need": max(v["tokens"]["max"] for v in out.values()), "positions": out, "max_ctx": max_ctx()}


def active(engine) -> RepliesFile | None:
    return getattr(engine, "replies_src", None)


@contextlib.contextmanager
def use(owner, path: str | Path | None):
    """この中だけ、返事の位置を返事のファイルで読む(path が None なら何もしない)。"""
    if path in (None, ""):
        yield None
        return
    rf = RepliesFile(path)
    if hasattr(owner, "_make_engine") and owner._engine is None:
        prev = getattr(owner, "_replies_pending", None)
        owner._replies_pending = rf
        try:
            yield rf
        finally:
            owner._replies_pending = prev
            if owner._engine is not None:
                owner._engine.replies_src = prev
        return
    engine = owner.engine if hasattr(owner, "_make_engine") else owner
    prev = getattr(engine, "replies_src", None)
    engine.replies_src = rf
    try:
        yield rf
    finally:
        engine.replies_src = prev


def export_rows(session, contrast, out: str | Path, *, layers: list[int], positions: list[str], max_examples: int | None = None,
                progress=None) -> dict:
    """質問ごとに、選んだ層の残差(l_out)を npz に書く(文は入れない)。"""
    import numpy as np

    from .capture import Capture
    from .direction import load_contrast
    from .inkling_pipeline import contrast_items, run_with
    from .reverse import contrast_sequences
    from .think import ThinkFormat, current
    cs, _ = load_contrast(contrast)
    e = session.engine
    n_main = int(session.weights.n_main)
    Ls = sorted({int(L) for L in layers})
    if not Ls:
        raise GneError("BAD_ARGS", "--layers が要ります(例 10,20,30)")
    bad = [L for L in Ls if not 0 <= L < n_main - 1]
    if bad:
        raise GneError("BAD_ARGS", f"層 {bad[0]} は読めません(0〜{n_main - 2}。最後の層は行が間引かれる)")
    think = current(e)
    rf = active(e)
    fmt = ThinkFormat(e) if think[0] else None
    if fmt is None and any(p != "last" for p in positions):
        raise GneError("BAD_ARGS", "last 以外の位置は思考ありのとき(--thinking)だけです")
    seqs = contrast_sequences(e, cs)
    arrs: dict = {}
    base = list(getattr(session.engine, "base_info", None) or [])
    meta = {**({"base_lora": base} if base else {}),
            "contrast": cs.name, "contrast_sha": cs.sha, "prompt_ids_sha": ids_sha(prompt_ids_of(seqs)),
            "thinking": bool(think[0]), "reasoning_effort": think[1], "model_id": session.meta.model_id,
            "replies_from": rf.record() if rf is not None else None, "positions": {}}
    names = {f"l_out-{L}": k for k, L in enumerate(Ls)}
    cap = Capture()
    for pos in positions:
        if fmt is None:
            from .inkling_pipeline import _thin
            idx = {sd: _thin(list(range(len(seqs[sd]))), max_examples) for sd in "AB"}
            ci = {"items": {sd: [(seqs[sd][i][0], [len(seqs[sd][i][0]) - 1]) for i in idx[sd]] for sd in "AB"},
                  "index": idx, "skipped": {"A": 0, "B": 0}, "sides": {"A": None, "B": None}}
        else:
            ci = contrast_items(session, cs, pos, max_examples=max_examples, progress=progress, fmt=fmt)
        need = max(len(ids) for sd in "AB" for ids, _ in ci["items"][sd])
        rd = type("R", (), {})()
        rd.e, rd.cap, rd.need = e, cap, need
        key = re.sub(r"[^\w]+", "_", pos).strip("_") or "pos"
        for sd in "AB":
            side = (ci.get("sides") or {}).get(sd)
            vecs, lora = side if isinstance(side, tuple) else (None, side)
            X = np.zeros((len(ci["items"][sd]), len(Ls), int(session.meta.n_embd)), np.float32)
            nr = np.zeros(len(ci["items"][sd]), np.int32)
            e.set_cvec(e.probe_ctx(cap, need=need), vecs or None)
            for j, (ids, rows) in enumerate(ci["items"][sd]):
                got = run_with(rd, ids, lambda nm: nm in names, lora)
                for nm, k in names.items():
                    X[j, k] = got[nm][rows].astype(np.float64).mean(axis=0)
                nr[j] = len(rows)
            e.set_cvec(e.probe_ctx(cap, need=need), None)
            arrs[f"{key}_{sd}"] = X
            arrs[f"{key}_{sd}_index"] = np.array(ci["index"][sd], np.int32)
            if ci.get("sample") is not None:
                arrs[f"{key}_{sd}_sample"] = np.array(ci["sample"][sd], np.int32)
            arrs[f"{key}_{sd}_n_rows"] = nr
            if ci.get("labels"):
                arrs[f"{key}_{sd}_label"] = np.array([x if x is not None else "" for x in ci["labels"][sd]])
        meta["positions"][pos] = {"key": key, "n": {sd: len(ci["items"][sd]) for sd in "AB"}, "skipped": ci.get("skipped"),
                                  **({"skipped_long": ci["skipped_long"]} if ci.get("skipped_long") else {}),
                                  **({"tokens": ci["tokens"]} if ci.get("tokens") else {})}
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, layers=np.array(Ls, np.int32), positions=np.array(list(positions)), meta=json.dumps(meta, ensure_ascii=False), **arrs)
    return {"path": str(p), **meta, "layers": Ls}
