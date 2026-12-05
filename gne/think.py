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


def template_thinks(template: str | None) -> bool:
    """The template opens a `<think>` block (it reads enable_thinking and writes </think>)."""
    t = template or ""
    return "enable_thinking" in t and THINK_OPEN_TEXT in t and THINK_CLOSE_TEXT in t


def thinks_by_default(template: str | None) -> bool:
    """The template thinks unless told not to (enable_thinking undefined → <think> opened), as Qwen3.8, Bonsai 2.5 and Qwen4 do."""
    t = template or ""
    if not template_thinks(t):
        return False
    if (re.search(r"enable_thinking\s+is\s+undefined\s+or\s+enable_thinking\s+is\s+true", t)
            or re.search(r"enable_thinking\s+is\s+defined\s+and\s+enable_thinking\s+is\s+false", t)):
        return True
    return _opens_think_unasked(t)


def _opens_think_unasked(template: str) -> bool:
    """Render one user turn without passing enable_thinking and see whether the generation prompt ends with an opened
    `<think>`. Covers templates that decide it another way (Qwen4: enable_thinking none → reasoning effort high)."""
    from .engine import template_env
    try:
        text = template_env().from_string(template).render(messages=[{"role": "user", "content": "Hi"}],
                                                           add_generation_prompt=True, bos_token="", eos_token="")
    except Exception:                    # a template that cannot be drawn this way keeps gne's default (no thinking)
        return False
    return text.rstrip().endswith(THINK_OPEN_TEXT)


class ThinkFormat:
    """Token ids of `<think>` / `</think>` and the reply split. engine: tokenize / token_text / is_eog."""

    def __init__(self, engine):
        ids_o = engine.tokenize(THINK_OPEN_TEXT, parse_special=True)
        ids_c = engine.tokenize(THINK_CLOSE_TEXT, parse_special=True)
        if len(ids_c) != 1:
            raise GneError("ARCH_UNSUPPORTED", f"{THINK_CLOSE_TEXT} が 1 つのトークンになりません(このモデルの思考の欄は読めません)")
        self.open_id = int(ids_o[0]) if len(ids_o) == 1 else None
        self.close_id = int(ids_c[0])
        self.engine = engine
        self.name = "think"

    def _blank(self, tok: int) -> bool:
        return not self.engine.token_text(int(tok), special=True).strip()

    def mark(self, reply: list[int]) -> tuple[int, int] | None:
        """(k, a) like split, but a may point past the answer (an empty answer: EOG or the end right after `</think>`).
        None when there is no `</think>`. evalx.ink_answer reads the answer from reply[a:] up to the EOG."""
        r = list(reply)
        if self.close_id not in r:
            return None
        k = r.index(self.close_id)
        a = k + 1
        while a < len(r) and not self.engine.is_eog(r[a]) and self._blank(r[a]):
            a += 1
        return k, a

    def split(self, reply: list[int]) -> tuple[int, int] | None:
        """(k, a): reply[k] is `</think>`, reply[a] is the first answer token (after the whitespace that follows). None when
        the reply has no `</think>` (cut inside the reasoning) or no answer token after it."""
        r = list(reply)
        while r and self.engine.is_eog(r[-1]):
            r.pop()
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
        return text.split(THINK_CLOSE_TEXT, 1)[1].lstrip() if THINK_CLOSE_TEXT in (text or "") else ""


class ThinkMarks:
    """Same interface as inkling.ReplyMarks for a `<think>` model rendered with thinking on: the reply starts inside the
    reasoning (the template opened `<think>`), so the display gets LEAD before the first token, and `</think>` (the model's own
    token) closes it. render() gives `<think>\n reasoning … </think> … answer`, which inkling.answer_part and the UI's
    splitThink read the same way as Inkling 2's display text."""

    LEAD = "<think>\n"

    def __init__(self, engine):
        self.fmt = ThinkFormat(engine)
        self.think, self.text = None, self.fmt.close_id
        self.open = True

    def piece(self, tok: int) -> str | None:
        if self.open and int(tok) == self.fmt.close_id:
            self.open = False
            return THINK_CLOSE_TEXT
        return None

    def render(self, engine, token_ids: list[int]) -> str:
        body = [int(t) for t in token_ids if not engine.is_eog(int(t))]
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


def is_reply_position(positions) -> bool:
    s = str(positions or "")
    return s in REPLY_POSITIONS or s.startswith("after:")


CAPTURE_MAX = 4096          # the longest prompt + reasoning + answer the head-output capture takes in one batch


@contextlib.contextmanager
def capture_room(engine, need: int):
    """Raise the head-output capture's one-batch length (engine.probe_ubatch, 512) to `need` while measuring reply positions
    with thinking on (question + reasoning + answer is often longer than 512; those conversations were dropped before)."""
    old = int(getattr(engine, "probe_ubatch", 512))
    want = min(int(need), CAPTURE_MAX)
    if want <= old:
        yield
        return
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
