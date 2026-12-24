"""Thinking (`<think> … </think>`) chat templates (Qwen3-style: Qwen3.5 / 3.8, Ternary-Bonsai 2.5 and others).

gne renders prompts without thinking by default (engine.render_chat, enable_thinking=False). On these models the template then
writes an empty `<think>\\n\\n</think>\\n\\n` and the model answers at once. With thinking on (engine.thinking(True, effort)) the
generation prompt ends with an opened `<think>\\n`, the model writes its reasoning, closes it with `</think>` and then answers.

Positions with thinking on (the reply-based ones share Inkling 2's machinery in inkling_pipeline.py: the unedited model's greedy
reply per question, cached, then the rows read from prompt + reply):
- last: the last prompt token, which is the opened `<think>` line (where the reasoning starts)
- answer: the position whose output decides the first answer token (the last token before the answer, after `</think>`)
- response: the positions deciding the answer tokens (up to ANSWER_TOKENS); reasoning: the positions deciding the reasoning
  tokens and `</think>`; after:<regex>: right after a match in the answer text
Replies are generated up to REASON_TOKENS + ANSWER_TOKENS tokens; a reply still inside the reasoning at the cap has no answer
and is dropped from answer / response / after (and from reasoning, whose end is not known), with the count shown."""
from __future__ import annotations

import contextlib
import re
import threading

from .steer import GneError

THINK_OPEN_TEXT, THINK_CLOSE_TEXT = "<think>", "</think>"
MISTRAL_OPEN_TEXT, MISTRAL_CLOSE_TEXT = "[THINK]", "[/THINK]"
MUSE_EOM_TEXT, MUSE_MSG_TEXT, MUSE_START_TEXT = "<|eom|>", "<|message|>", "<|start|>"


def _is_muse_template(template: str | None) -> bool:
    """Muse Glimmer 1.5 style template: `<|start|>assistant to=self<|message|> ... <|eom|>` then `to=user<|message|>`."""
    t = template or ""
    return "<|start|>assistant to=self<|message|>" in t and MUSE_EOM_TEXT in t and MUSE_MSG_TEXT in t


def _is_mistral_think_template(template: str | None) -> bool:
    """Mistral v15 style template (e.g. NemoChonk): `[THINK] ... [/THINK]`."""
    t = template or ""
    return MISTRAL_OPEN_TEXT in t and MISTRAL_CLOSE_TEXT in t


def _hy_think_tokens(template: str | None) -> tuple[str, str] | None:
    """Hy4 / Hy4.1-flash style template: `{%- set HYTK = ':6124c78e' %}` + `<think{}>` / `</think{}>`."""
    t = template or ""
    m = re.search(r"set\s+HYTK\s*=\s*['\"]([^'\"]+)['\"]", t)
    if m and "'<think{}>'.format(HYTK)" in t and "'</think{}>'.format(HYTK)" in t:
        s = m.group(1)
        return f"<think{s}>", f"</think{s}>"
    m2 = re.search(r"(<think:[^>\s]+>)", t)
    if m2:
        ot = m2.group(1)
        ct = "</" + ot[1:]
        if ct in t:
            return ot, ct
    return None


def template_thinks(template: str | None) -> bool:
    """The template opens a `<think>` block (Qwen3), Mistral `[THINK]` block, Muse `to=self`, or Hy4 `<think:...>`."""
    t = template or ""
    if _is_muse_template(t) or _is_mistral_think_template(t) or _hy_think_tokens(t) is not None:
        return True
    return "enable_thinking" in t and THINK_OPEN_TEXT in t and THINK_CLOSE_TEXT in t


def thinks_by_default(template: str | None) -> bool:
    """The template thinks unless told not to (Qwen3.8 / Bonsai 2.5 / Qwen4 / Muse Glimmer / Mistral v15 / Hy4.1-flash)."""
    t = template or ""
    if _is_muse_template(t) or _is_mistral_think_template(t) or _hy_think_tokens(t) is not None:
        return True
    if not template_thinks(t):
        return False
    if (re.search(r"enable_thinking\s+is\s+undefined\s+or\s+enable_thinking\s+is\s+true", t)
            or re.search(r"enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false", t)):
        return True
    return _opens_think_unasked(t)


def _opens_think_unasked(template: str) -> bool:
    """Render one user turn without passing enable_thinking and see whether the generation prompt ends with an opened
    `<think>`, `[THINK]`, or Hy4 `<think:...>`."""
    from .engine import template_env
    try:
        text = template_env().from_string(template).render(messages=[{"role": "user", "content": "Hi"}],
                                                           add_generation_prompt=True, bos_token="", eos_token="")
    except Exception:                    # a template that cannot be drawn this way keeps gne's default (no thinking)
        return False
    hy = _hy_think_tokens(template)
    opens = (THINK_OPEN_TEXT, MISTRAL_OPEN_TEXT) + ((hy[0],) if hy is not None else ())
    return text.rstrip().endswith(opens)


class ThinkFormat:
    """Token ids of `<think>` / `</think>` (or Muse `<|eom|>` / `<|message|>`) and the reply split."""

    def __init__(self, engine):
        self.engine = engine
        if _is_muse_template(getattr(engine, "chat_template", None)):
            ids_c = engine.tokenize(MUSE_EOM_TEXT, parse_special=True)
            ids_m = engine.tokenize(MUSE_MSG_TEXT, parse_special=True)
            ids_s = engine.tokenize(MUSE_START_TEXT, parse_special=True)
            if len(ids_c) != 1 or len(ids_m) != 1:
                raise GneError("ARCH_UNSUPPORTED", f"{MUSE_EOM_TEXT} / {MUSE_MSG_TEXT} が 1 つのトークンになりません")
            self.open_id = None
            self.close_id = int(ids_c[0])
            self.msg_id = int(ids_m[0])
            self.start_id = int(ids_s[0]) if len(ids_s) == 1 else None
            self.name = "muse"
            return
        if _is_mistral_think_template(getattr(engine, "chat_template", None)):
            ids_o = engine.tokenize(MISTRAL_OPEN_TEXT, parse_special=True)
            ids_c = engine.tokenize(MISTRAL_CLOSE_TEXT, parse_special=True)
            if len(ids_c) != 1:
                raise GneError("ARCH_UNSUPPORTED", f"{MISTRAL_CLOSE_TEXT} が 1 つのトークンになりません(このモデルの思考の欄は読めません)")
            self.open_id = int(ids_o[0]) if len(ids_o) == 1 else None
            self.close_id = int(ids_c[0])
            self.msg_id = None
            self.start_id = None
            self.name = "mistral"
            return
        hy = _hy_think_tokens(getattr(engine, "chat_template", None))
        if hy is not None:
            ot, ct = hy
            ids_o = engine.tokenize(ot, parse_special=True)
            ids_c = engine.tokenize(ct, parse_special=True)
            if len(ids_c) != 1:
                raise GneError("ARCH_UNSUPPORTED", f"{ct} が 1 つのトークンになりません(このモデルの思考の欄は読めません)")
            self.open_id = int(ids_o[0]) if len(ids_o) == 1 else None
            self.close_id = int(ids_c[0])
            self.open_text = ot
            self.close_text = ct
            self.msg_id = None
            self.start_id = None
            self.name = "hy"
            return
        ids_o = engine.tokenize(THINK_OPEN_TEXT, parse_special=True)
        ids_c = engine.tokenize(THINK_CLOSE_TEXT, parse_special=True)
        if len(ids_c) != 1:
            raise GneError("ARCH_UNSUPPORTED", f"{THINK_CLOSE_TEXT} が 1 つのトークンになりません(このモデルの思考の欄は読めません)")
        self.open_id = int(ids_o[0]) if len(ids_o) == 1 else None
        self.close_id = int(ids_c[0])
        self.open_text = THINK_OPEN_TEXT
        self.close_text = THINK_CLOSE_TEXT
        self.msg_id = None
        self.start_id = None
        self.name = "think"

    def _blank(self, tok: int) -> bool:
        return not self.engine.token_text(int(tok), special=True).strip()

    def _muse_cut(self, r: list[int]) -> tuple[int, int] | None:
        """Muse reply: ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...`.
        Returns (k, a) where r[k] is `<|eom|>` closing reasoning and r[a] is the first token after `to=user<|message|>`."""
        if self.close_id not in r:
            return None
        k = r.index(self.close_id)
        msg_pos = [j for j in range(k + 1, len(r)) if r[j] == self.msg_id]
        if not msg_pos:
            return None
        pick = None
        for j in msg_pos:
            h_start = k + 1
            if self.start_id is not None:
                for p in range(j - 1, k, -1):
                    if r[p] == self.start_id:
                        h_start = p + 1
                        break
            hdr = self.engine.detokenize(r[h_start:j])
            if "to=user" in hdr:
                pick = j
                break
        if pick is None:
            pick = msg_pos[0]
        a = pick + 1
        while a < len(r) and not self.engine.is_eog(r[a]) and self._blank(r[a]):
            a += 1
        return k, a

    def mark(self, reply: list[int]) -> tuple[int, int] | None:
        """(k, a) like split, but a may point past the answer (an empty answer: EOG or the end right after `</think>`).
        None when there is no closing mark. evalx.ink_answer reads the answer from reply[a:] up to the EOG."""
        r = list(reply)
        if self.name == "muse":
            return self._muse_cut(r)
        if self.close_id not in r:
            return None
        k = r.index(self.close_id)
        a = k + 1
        while a < len(r) and not self.engine.is_eog(r[a]) and self._blank(r[a]):
            a += 1
        return k, a

    def split(self, reply: list[int]) -> tuple[int, int] | None:
        """(k, a): reply[k] is the thinking close token, reply[a] is the first answer token. None when
        the reply has no close token (cut inside the reasoning) or no answer token after it."""
        r = list(reply)
        while r and self.engine.is_eog(r[-1]):
            r.pop()
        if self.name == "muse":
            got = self._muse_cut(r)
            if got is None or got[1] >= len(r):
                return None
            return got
        if self.close_id not in r:
            return None
        k = r.index(self.close_id)
        a = k + 1
        while a < len(r) and self._blank(r[a]):
            a += 1
        if a >= len(r):
            return None
        return k, a

    def answer_text(self, text: str) -> str:
        """The answer part of a decoded reply ('' when the reasoning was not closed)."""
        s = text or ""
        if self.name == "muse":
            m = re.search(r"to=user<\|message\|>", s)
            if m:
                ans = s[m.end():]
            elif MUSE_EOM_TEXT in s and MUSE_MSG_TEXT in s.split(MUSE_EOM_TEXT, 1)[1]:
                ans = s.split(MUSE_EOM_TEXT, 1)[1].split(MUSE_MSG_TEXT, 1)[1]
            else:
                return ""
            for end in ("<|eot|>", "<|end_of_text|>", MUSE_EOM_TEXT):
                if end in ans:
                    ans = ans.split(end, 1)[0]
            return ans.lstrip()
        if self.name == "mistral":
            return s.split(MISTRAL_CLOSE_TEXT, 1)[1].lstrip() if MISTRAL_CLOSE_TEXT in s else ""
        if self.name == "hy":
            ct = getattr(self, "close_text", THINK_CLOSE_TEXT)
            return s.split(ct, 1)[1].lstrip() if ct in s else ""
        return s.split(THINK_CLOSE_TEXT, 1)[1].lstrip() if THINK_CLOSE_TEXT in s else ""


class ThinkMarks:
    """Same interface as inkling.ReplyMarks for a `<think>` (or Muse) model rendered with thinking on: the reply starts inside the
    reasoning, so the display gets LEAD before the first token, and `</think>` closes it. render() gives
    `<think>\n reasoning … </think> … answer`, which inkling.answer_part and the UI's splitThink read consistently."""

    LEAD = "<think>\n"

    def __init__(self, engine):
        self.fmt = ThinkFormat(engine)
        self.think, self.text = None, self.fmt.close_id
        self.open = True

    def piece(self, tok: int) -> str | None:
        if self.open and self.fmt.name in ("mistral", "hy") and self.fmt.open_id is not None and int(tok) == self.fmt.open_id:
            return ""
        if self.open and int(tok) == self.fmt.close_id:
            self.open = False
            return THINK_CLOSE_TEXT
        return None

    def render(self, engine, token_ids: list[int]) -> str:
        body = [int(t) for t in token_ids if not engine.is_eog(int(t))]
        if self.fmt.name == "muse":
            got = self.fmt.mark(body)
            if got is None:
                r_txt = engine.detokenize(body)
                if MUSE_MSG_TEXT in r_txt:
                    r_txt = r_txt.split(MUSE_MSG_TEXT, 1)[1]
                self.open = True
                return f"{self.LEAD}{r_txt}\n{THINK_CLOSE_TEXT}"
            k, a = got
            r_txt = engine.detokenize(body[:k])
            if MUSE_MSG_TEXT in r_txt:
                r_txt = r_txt.split(MUSE_MSG_TEXT, 1)[1]
            a_txt = engine.detokenize(body[a:])
            self.open = True
            return f"{self.LEAD}{r_txt}{THINK_CLOSE_TEXT}\n\n{a_txt}"
        if self.fmt.name in ("mistral", "hy"):
            ot = MISTRAL_OPEN_TEXT if self.fmt.name == "mistral" else getattr(self.fmt, "open_text", THINK_OPEN_TEXT)
            got = self.fmt.mark(body)
            if got is None:
                r_txt = engine.detokenize(body)
                if r_txt.startswith(ot):
                    r_txt = r_txt[len(ot):].lstrip("\n")
                self.open = True
                return f"{self.LEAD}{r_txt}\n{THINK_CLOSE_TEXT}"
            k, a = got
            r_txt = engine.detokenize(body[:k])
            if r_txt.startswith(ot):
                r_txt = r_txt[len(ot):].lstrip("\n")
            a_txt = engine.detokenize(body[a:])
            self.open = True
            return f"{self.LEAD}{r_txt}{THINK_CLOSE_TEXT}\n\n{a_txt}"
        out = self.LEAD + engine.detokenize(body)
        if self.fmt.close_id not in body:                # cut inside the reasoning (length cap)
            out += "\n" + THINK_CLOSE_TEXT
        self.open = True
        return out

    def reasoning_tokens(self, token_ids) -> int:
        body = [int(t) for t in token_ids if not self.fmt.engine.is_eog(int(t))]
        return body.index(self.fmt.close_id) if self.fmt.close_id in body else len(body)


def reply_marks(session, thinking_on: bool):
    """The display marks for a reply: Inkling 2 → ReplyMarks, a `<think>` model with thinking on → ThinkMarks, else None."""
    if getattr(getattr(session, "weights", None), "inkling", None) is not None:
        from .inkling import ReplyMarks
        return ReplyMarks(session.engine)
    return ThinkMarks(session.engine) if thinking_on else None


def reasoning_count(marks, token_ids) -> int | None:
    if marks is None:
        return None
    if isinstance(marks, ThinkMarks):
        return marks.reasoning_tokens(token_ids)
    from .inkling import reasoning_tokens
    return reasoning_tokens(marks, token_ids)


def resolve(engine, thinking, effort) -> tuple[bool, object]:
    """Check a thinking request against the model's template: (on, effort). effort is validated with the template's own names."""
    from .chat import effort_value
    on = bool(thinking)
    if not on:
        if effort not in (None, ""):
            raise GneError("BAD_ARGS", "reasoning_effort は思考ありのとき(thinking)だけです")
        return False, None
    if not template_thinks(engine.chat_template):
        raise GneError("ARCH_UNSUPPORTED", "このモデルのチャットテンプレートには思考の欄(<think>)がありません",
                       "thinking は Qwen3 の形の <think> … </think> を書くモデルで使います")
    return True, effort_value(engine.chat_template, effort)


def direction_think(ds) -> tuple[bool, object]:
    """The rendering a direction was built with ((thinking, effort)); directions made before this was recorded count as off."""
    m = getattr(ds, "meta", {}) or {}
    on = bool(m.get("thinking", False))
    eff = m.get("reasoning_effort") if on else None
    return on, (eff if eff not in ("", None) else None)


def active(engine, ds=None) -> tuple[bool, object]:
    """The rendering to measure with: the entry's choice (engine.thinking) if one is active, else the direction's record."""
    ctx = getattr(engine, "think_ctx", None)
    if ctx is not None:
        return ctx
    return direction_think(ds) if ds is not None else (False, None)


def current(engine) -> tuple[bool, object]:
    """(thinking, effort) the engine renders with now."""
    on = bool(getattr(engine, "think_default", False))
    return on, (getattr(engine, "template_vars", {}) or {}).get("reasoning_effort") if on else None


REPLY_POSITIONS = ("answer", "response", "reasoning")


def parse_reasoning_head(positions) -> int | None:
    """`reasoning_head:<N>` (N >= 1 の整数) から N を取り出す。該当しなければ None。"""
    s = str(positions or "").strip()
    if not s.startswith("reasoning_head:"):
        return None
    arg = s[len("reasoning_head:"):].strip()
    if arg.isdigit() and int(arg) >= 1:
        return int(arg)
    return None


def is_reply_position(positions) -> bool:
    s = str(positions or "").strip()
    return s in REPLY_POSITIONS or s.startswith("after:") or s.startswith("reasoning_head:")


KNOWN_POSITIONS = ("last", "all", "assistant") + REPLY_POSITIONS


def split_positions(positions) -> list[str]:
    """位置の書き方 → 位置の並び。リストはそのまま、"answer,reasoning" はカンマで分ける。分けた片が位置の名前でなければ
    (after:<正規表現> の中のカンマ)分けずに 1 つの位置とする。"""
    if isinstance(positions, list | tuple):
        return [str(x).strip() for x in positions if str(x).strip()] or ["last"]
    s = str(positions if positions not in (None, "") else "last").strip()
    parts = [x.strip() for x in s.split(",")]
    if len(parts) > 1 and all(
        x in KNOWN_POSITIONS or (x.startswith("after:") and len(x) > 6) or parse_reasoning_head(x) is not None
        for x in parts
    ):
        return parts
    return [s]


CAPTURE_UB_MAX = 2048       # ヘッドの出力の捕捉(flash attention を切ったコンテキスト)の 1 回の ubatch の上限
CAPTURE_ATTN_GB = 8.0       # その attention の行列(ヘッド数 × ubatch × 長さ × 4 バイト、softmax の写しで 2 倍)に使ってよい量(GiB)


def capture_ubatch(need: int, n_head: int) -> int:
    """ヘッドの出力の捕捉の 1 回の ubatch(トークン数)。flash attention を切ると attention の行列をそのまま持つので、
    ヘッド数 × ubatch × 長さ(256 の倍数)× 4 バイト × 2 が GNE_CAPTURE_ATTN_GB(既定 8 GiB)に収まる大きさにする(32 の倍数、
    32〜2048)。長い会話は何回かの ubatch に分けて流す(パターンを読まない捕捉だけ。attn.capture_attention)。"""
    import os
    try:
        gb = float(os.environ.get("GNE_CAPTURE_ATTN_GB") or CAPTURE_ATTN_GB)
    except ValueError as ex:
        raise GneError("BAD_ARGS", f"GNE_CAPTURE_ATTN_GB は数です({os.environ.get('GNE_CAPTURE_ATTN_GB')!r})") from ex
    n_kv = max(256, -(-int(need) // 256) * 256)
    ub = int(gb * 2 ** 30 / (max(1, int(n_head)) * n_kv * 4 * 2)) // 32 * 32
    return int(min(max(32, min(CAPTURE_UB_MAX, ub)), int(need)))


@contextlib.contextmanager
def capture_room(engine, need: int, n_head: int = 64):
    """Size the head-output capture's ubatch (engine.probe_ubatch, 512) for conversations up to `need` tokens while measuring
    (question + reasoning + answer is often longer than 512). The ubatch is bounded by the memory of the non-flash attention
    matrix (capture_ubatch); longer conversations run as several ubatches (no conversation is dropped for its length)."""
    old = int(getattr(engine, "probe_ubatch", 512))
    if int(need) <= old:
        yield
        return
    want = capture_ubatch(need, n_head)
    engine.free_attn_probe()
    engine.probe_ubatch = want
    try:
        yield
    finally:
        engine.free_attn_probe()
        engine.probe_ubatch = old


_REC = threading.local()


def recording() -> dict | None:
    """The rendering of the stage running in this thread ({"on", "effort"}), set by engine.thinking on models whose template has
    the thinking switch; Recipe.save writes it so a recipe says whether it was built with thinking. None outside."""
    return getattr(_REC, "value", None)


@contextlib.contextmanager
def record(value: dict | None):
    prev = getattr(_REC, "value", None)
    _REC.value = value
    try:
        yield
    finally:
        _REC.value = prev


THINK_DEFAULT_POSITION = "answer"      # the default position of a run made with thinking (the user's decision, 2026-11-25)


def default_positions(thinking_on: bool, given_positions) -> tuple[str | None, bool]:
    """(positions to use, whether it is the thinking default). An explicit choice always wins; a run with thinking uses
    `answer` (the answer start), a run without keeps the old default (None = leave it to the caller's default, `last`)."""
    if given_positions not in (None, ""):
        return str(given_positions), False
    return (THINK_DEFAULT_POSITION, True) if thinking_on else (None, False)
