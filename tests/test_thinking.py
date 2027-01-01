"""Thinking (`<think> … </think>`) models: template detection, reply split, positions, effort names, display marks.

Model-free: the Qwen3-style template switches (Bonsai 2.5 / Qwen3.8 form), the effort names read from `not in (...)`, the reply
split (whitespace after </think> skipped, replies cut inside the reasoning), the rows for last / answer / response / reasoning /
after, the eval answer extraction, the display marks (chat / OpenAI API), and the rendering switch (engine.thinking).
Real model (GNE_TEST_THINK_MODEL = a GGUF whose template thinks by default, e.g. Ternary-Bonsai 2.5 with LLAMA_CPP_LIB_PATH):
the rendered prompt ends with the opened <think>, and the answer position's next token is the first answer token.
"""
import os

import pytest

from gne.steer import GneError

QWEN_TPL = (
    "{%- if reasoning_effort is defined %}{%- if reasoning_effort not in ('xhigh', 'medium', 'low') %}{{ raise_exception('bad') }}"
    "{%- endif %}{%- endif %}"
    "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if enable_thinking is undefined or enable_thinking is true %}"
    "{{ '<think>\\n' }}{%- else %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}")
OFF_TPL = (
    "{%- for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- if enable_thinking is defined and enable_thinking is true %}"
    "{{ '<think>\\n' }}{%- else %}{{ '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}")

OPEN, CLOSE, NL, NL2, EOG = 900, 901, 198, 271, 999


class E:
    """Token text: OPEN/CLOSE are the think marks, NL/NL2 whitespace, 50.. words."""
    text = {OPEN: "<think>", CLOSE: "</think>", NL: "\n", NL2: "\n\n", 50: "Hi", 51: ".", 52: " Ok", 5: "hmm", 6: " so"}

    def tokenize(self, s, parse_special=False):
        return {"<think>": [OPEN], "</think>": [CLOSE]}[s]

    def token_text(self, t, special=False):
        return self.text.get(int(t), "x")

    def token_bytes(self, t):
        return self.text.get(int(t), "x").encode()

    def detokenize(self, ids):
        return "".join(self.text.get(int(t), "x") for t in ids if t != EOG)

    def is_eog(self, t):
        return int(t) == EOG


def test_template_switch_and_default():
    from gne.think import template_thinks, thinks_by_default
    assert template_thinks(QWEN_TPL) and thinks_by_default(QWEN_TPL)
    assert template_thinks(OFF_TPL) and not thinks_by_default(OFF_TPL)        # switch, but off unless asked
    assert not template_thinks("{{ messages }}") and not thinks_by_default(None)


def test_effort_names_from_not_in_list():
    from gne.chat import effort_choices, effort_value
    assert effort_choices(QWEN_TPL) == ["xhigh", "medium", "low"]
    assert effort_value(QWEN_TPL, "medium") == "medium" and effort_value(QWEN_TPL, None) is None
    for bad in ("high", "0.5"):                                                 # names only (no number) for this template
        with pytest.raises(GneError):
            effort_value(QWEN_TPL, bad)
    ink = "{% set effort_map = {'low': 0.2, 'high': 0.8} %}{{ reasoning_effort }}"
    assert effort_choices(ink) == ["low", "high"] and effort_value(ink, "0.5") == 0.5   # Inkling 2's form is unchanged


def test_reply_split_and_mark():
    from gne.think import ThinkFormat
    f = ThinkFormat(E())
    r = [5, 6, NL, CLOSE, NL2, 50, 51, 52, EOG]
    assert f.split(r) == (3, 5)                                                 # answer starts after the whitespace
    assert f.split([5, 6, 6, EOG]) is None                                      # cut inside the reasoning
    assert f.split([5, CLOSE, NL2, EOG]) is None                                # no answer token
    assert f.mark([5, CLOSE, NL2, EOG]) == (1, 3)                               # empty answer for eval: a points at the EOG
    assert f.answer_text("hmm\n</think>\n\nHi.") == "Hi." and f.answer_text("hmm so") == ""


def test_rows_for_think_positions():
    from gne.inkling_pipeline import rows_for
    from gne.think import ThinkFormat
    e = E()
    sp = ThinkFormat(e).split
    ids = [1, 2, OPEN, NL]                                                      # prompt ends with the opened <think>\n
    reply = [5, 6, NL, CLOSE, NL2, 50, 51, 52, EOG]
    assert rows_for(e, "last", None, ids, 1, None, sp) == (ids, [3])            # last = the opened <think> line
    full, pos = rows_for(e, "answer", None, ids, 1, reply, sp)
    assert full == ids + reply[:5] and pos == [8] and full[pos[0]] == NL2       # the whitespace token before the first answer token
    full, pos = rows_for(e, "response", None, ids, 1, reply, sp)
    assert full == ids + reply[:8] and pos == [8, 9, 10]                        # positions deciding 50, 51, 52
    full, pos = rows_for(e, "reasoning", None, ids, 1, reply, sp)
    assert pos == [3, 4, 5, 6] and full[-1] == CLOSE                            # positions deciding the reasoning and </think>
    full, pos = rows_for(e, "after", r"\.", ids, 1, reply, sp)
    assert pos == [10] and full[pos[0]] == 51                                   # right after "." in the answer
    assert rows_for(e, "answer", None, ids, 1, [5, 6, 6, EOG], sp) is None      # cut inside the reasoning: dropped


def test_inkling_rows_unchanged_with_split_argument():
    from gne.inkling_pipeline import _ink_split, rows_for
    e = E()
    reply = [5, 6, 7, 50, 51, EOG]
    assert rows_for(e, "answer", None, [1, 2], 1, reply, 7) == rows_for(e, "answer", None, [1, 2], 1, reply, _ink_split(e, 7))
    assert rows_for(e, "answer", None, [1, 2], 1, reply, 7) == ([1, 2, 5, 6, 7], [4])


def test_eval_answer_extraction_think():
    from gne.evalx import ink_answer
    from gne.think import ThinkFormat
    e = E()
    mark = ThinkFormat(e).mark
    o = ink_answer(e, {"token_ids": [5, 6, NL, CLOSE, NL2, 50, 51, EOG], "finish": "eog"}, 8, mark)
    assert o["answer"] and o["text"] == "Hi." and o["reasoning_tokens"] == 3 and o["answer_at"] == 5 and o["finish"] == "eog"
    o = ink_answer(e, {"token_ids": [5, 6, 6], "finish": "length"}, 8, mark)
    assert not o["answer"] and o["text"] == "" and o["reasoning_tokens"] == 3
    o = ink_answer(e, {"token_ids": [5, 7, 50, EOG], "finish": "eog"}, 8, 7)    # Inkling 2: delimiter id, answer right after
    assert o["text"] == "Hi" and o["answer_at"] == 2


def test_display_marks_fold_like_inkling():
    from gne.inkling import answer_part
    from gne.think import ThinkMarks, reasoning_count
    e = E()
    m = ThinkMarks(e)
    toks = [5, 6, NL, CLOSE, NL2, 50, 51, EOG]
    pieces = [m.piece(t) for t in toks]
    assert pieces[3] == "</think>" and not m.open and all(p is None for i, p in enumerate(pieces) if i != 3)
    shown = m.render(e, toks)
    assert shown == "<think>\nhmm so\n</think>\n\nHi." and answer_part(shown) == "Hi."
    assert reasoning_count(m, toks) == 3
    cut = m.render(e, [5, 6])
    assert cut.endswith("\n</think>") and answer_part(cut) == ""                # cut inside the reasoning: no answer


def test_render_switch_follows_thinking_context(monkeypatch):
    import gne.engine as eng
    from gne.engine import Engine, render_template
    monkeypatch.setattr(eng.C, "llama_vocab_bos", lambda v: 0, raising=False)
    monkeypatch.setattr(eng.C, "llama_vocab_eos", lambda v: 0, raising=False)
    msgs = [{"role": "user", "content": "q"}]
    on = render_template(QWEN_TPL, msgs, enable_thinking=True)
    off = render_template(QWEN_TPL, msgs, enable_thinking=False)
    assert on.endswith("<think>\n") and off.endswith("<think>\n\n</think>\n\n")

    class Fake:                                   # the parts of Engine that render_chat / thinking use
        chat_template, template_vars, think_default, think_ctx, vocab = QWEN_TPL, {}, False, None, None
        render_chat = Engine.render_chat

        def token_text(self, t, special=False):
            return ""
        thinking = Engine.thinking
        with_template_vars = Engine.with_template_vars
    f = Fake()
    assert f.render_chat(msgs) == off                                           # gne's default outside a context: no thinking
    with f.thinking(True, "low"):
        assert f.render_chat(msgs) == on and f.template_vars.get("reasoning_effort") == "low" and f.think_ctx == (True, "low")
        assert f.render_chat(msgs, enable_thinking=False) == off               # an explicit flag still wins
    assert f.render_chat(msgs) == off and f.think_ctx is None and "reasoning_effort" not in f.template_vars
    with f.thinking(None):
        assert f.render_chat(msgs) == off                                       # None: leave the rendering as it is


def test_direction_record_and_active_choice():
    from gne.think import active, direction_think

    class D:
        meta = {"thinking": True, "reasoning_effort": "low"}

    class Old:
        meta = {"positions": "last"}

    class Eng:
        think_ctx = None
    assert direction_think(D()) == (True, "low") and direction_think(Old()) == (False, None)   # old directions: no thinking
    assert active(Eng(), D()) == (True, "low")                                  # no entry choice: the direction's record
    Eng.think_ctx = (False, None)
    assert active(Eng(), D()) == (False, None)                                  # the entry's choice wins


MODEL = os.environ.get("GNE_TEST_THINK_MODEL", "")


@pytest.mark.skipif(not MODEL, reason="GNE_TEST_THINK_MODEL (a GGUF whose template thinks by default) is not set")
def test_real_model_answer_position():
    """The rendered prompt ends with the opened <think>; the answer position's next token is the first non-blank answer token."""
    from gne.api import Session
    from gne.inkling_pipeline import rows_for
    from gne.think import ThinkFormat, thinks_by_default
    s = Session(MODEL, n_ctx=2048)
    e = s.engine
    assert thinks_by_default(e.chat_template)
    msgs = [{"role": "user", "content": "What is 2 + 3? Answer with one number."}]
    with e.thinking(True, None):
        ids = e.tokenize_prompt(e.render_chat(msgs))
    assert e.detokenize(ids[-3:]).rstrip().endswith("<think>")
    ctx = e.steer_ctx()
    r = e.generate_greedy(ctx, [ids], max_tokens=1200, stop_on_eog=True)[0]
    f = ThinkFormat(e)
    got = rows_for(e, "answer", None, ids, 1, list(r.token_ids), f.split)
    assert got is not None, "the reply did not close its reasoning within 1200 tokens"
    full, pos = got
    k, a = f.split(list(r.token_ids))
    assert pos == [len(ids) + a - 1] and r.token_ids[k] == f.close_id
    assert e.token_text(int(r.token_ids[a]), special=True).strip()                # the next token is a real answer token


def test_default_position_with_thinking():
    """A run with thinking defaults to `answer`; without thinking the caller's default (`last`) stays; an explicit choice wins."""
    from gne.think import default_positions
    assert default_positions(True, None) == ("answer", True)
    assert default_positions(True, "") == ("answer", True)
    assert default_positions(False, None) == (None, False)
    assert default_positions(True, "last") == ("last", False) and default_positions(False, "response") == ("response", False)


MUSE_TPL = (
    "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
    "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
    "{%- if reasoning -%}{{- '<|start|>assistant to=self<|message|>' ~ reasoning ~ '<|eom|>' -}}{%- endif -%}"
    "{{- '<|start|>assistant to=user<|message|>' ~ body ~ '<|eot|>' -}}"
)


def test_muse_glimmer_thinking_format_and_rows():
    from gne.chat import effort_choices, effort_value
    from gne.inkling import answer_part
    from gne.inkling_pipeline import rows_for
    from gne.think import ThinkFormat, ThinkMarks, template_thinks, thinks_by_default

    assert template_thinks(MUSE_TPL) and thinks_by_default(MUSE_TPL)
    assert effort_choices(MUSE_TPL) == ["low", "medium", "high", "xhigh"]
    assert effort_value(MUSE_TPL, None) is None and effort_value(MUSE_TPL, "high") == "high"

    START, MSG, EOM, EOT = 910, 911, 912, 913
    TO_SELF, TO_USER = 920, 921

    class MuseE:
        chat_template = MUSE_TPL
        text = {START: "<|start|>", MSG: "<|message|>", EOM: "<|eom|>", EOT: "<|eot|>",
                TO_SELF: " to=self", TO_USER: "assistant to=user", 5: "hmm", 6: " ok", 50: "Hi", 51: "."}

        def tokenize(self, s, parse_special=False):
            return {"<|start|>": [START], "<|message|>": [MSG], "<|eom|>": [EOM], "<|eot|>": [EOT]}[s]

        def token_text(self, t, special=False):
            return self.text.get(int(t), "x")

        def detokenize(self, ids):
            return "".join(self.text.get(int(t), "x") for t in ids if int(t) != EOT)

        def is_eog(self, t):
            return int(t) == EOT

    e = MuseE()
    f = ThinkFormat(e)
    assert f.name == "muse" and f.close_id == EOM and f.msg_id == MSG
    reply = [TO_SELF, MSG, 5, 6, EOM, START, TO_USER, MSG, 50, 51, EOT]
    assert f.split(reply) == (4, 8)
    assert f.split([TO_SELF, MSG, 5, 6, EOT]) is None
    assert f.split([TO_SELF, MSG, 5, EOM, START, TO_USER, MSG, EOT]) is None
    assert f.mark([TO_SELF, MSG, 5, EOM, START, TO_USER, MSG, EOT]) == (3, 7)
    assert f.answer_text(" to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>Hi.<|eot|>") == "Hi."
    assert f.answer_text(" to=self<|message|>hmm") == ""

    ids = [1, 2, START]
    full, pos = rows_for(e, "answer", None, ids, 1, reply, f.split)
    assert pos == [len(ids) + 7] and full[pos[0]] == MSG
    full, pos = rows_for(e, "reasoning", None, ids, 1, reply, f.split)
    assert pos == [2, 3, 4, 5, 6] and full[-1] == EOM

    m = ThinkMarks(e)
    shown = m.render(e, reply)
    assert shown == "<think>\nhmm ok</think>\n\nHi." and answer_part(shown) == "Hi."


MISTRAL_V15_TPL = (
    "{%- set effort = reasoning_effort | default('high', true) -%}"
    "{%- if effort not in ['low', 'high', 'max'] -%}{{ raise_exception('bad effort') }}{%- endif -%}"
    "{%- for message in messages -%}[INST]{{ message.content }}[/INST]"
    "{%- if message.reasoning -%}[THINK]{{ message.reasoning }}[/THINK]{%- endif -%}{%- endfor -%}"
)


def test_mistral_v15_thinking_format_and_effort():
    from gne.chat import effort_choices, effort_value
    from gne.inkling import answer_part
    from gne.inkling_pipeline import rows_for
    from gne.think import ThinkFormat, ThinkMarks, template_thinks, thinks_by_default

    assert template_thinks(MISTRAL_V15_TPL) and thinks_by_default(MISTRAL_V15_TPL)
    assert effort_choices(MISTRAL_V15_TPL) == ["low", "high", "max"]
    assert effort_value(MISTRAL_V15_TPL, "high") == "high"
    assert effort_value(MISTRAL_V15_TPL, "max") == "max"
    assert effort_value(MISTRAL_V15_TPL, None) is None
    for bad in ("medium", "xhigh", "0.5"):
        with pytest.raises(GneError):
            effort_value(MISTRAL_V15_TPL, bad)

    M_OPEN, M_CLOSE, M_EOG = 33, 34, 2

    class MistralE:
        chat_template = MISTRAL_V15_TPL
        text = {M_OPEN: "[THINK]", M_CLOSE: "[/THINK]", NL: "\n", 5: "step1", 6: " step2", 50: "Answer", 51: "!"}

        def tokenize(self, s, parse_special=False):
            return {"[THINK]": [M_OPEN], "[/THINK]": [M_CLOSE]}[s]

        def token_text(self, t, special=False):
            return self.text.get(int(t), "x")

        def detokenize(self, ids):
            return "".join(self.text.get(int(t), "x") for t in ids if int(t) != M_EOG)

        def is_eog(self, t):
            return int(t) == M_EOG

    e = MistralE()
    f = ThinkFormat(e)
    assert f.name == "mistral" and f.open_id == M_OPEN and f.close_id == M_CLOSE

    # Case A: reply starts with [THINK] (prompt ended at [/INST])
    reply_a = [M_OPEN, 5, 6, M_CLOSE, NL, 50, 51, M_EOG]
    assert f.split(reply_a) == (3, 5)
    assert f.answer_text("[THINK]step1 step2[/THINK]\nAnswer!") == "Answer!"
    assert f.answer_text("[THINK]step1 step2") == ""

    ids = [1, 10, 11]
    full, pos = rows_for(e, "answer", None, ids, 1, reply_a, f.split)
    assert pos == [len(ids) + 4] and full[pos[0]] == NL
    full, pos = rows_for(e, "reasoning", None, ids, 1, reply_a, f.split)
    assert full[-1] == M_CLOSE

    m = ThinkMarks(e)
    assert m.piece(M_OPEN) == "" and m.open
    assert m.piece(M_CLOSE) == "</think>" and not m.open
    shown = m.render(e, reply_a)
    assert shown == "<think>\nstep1 step2</think>\n\nAnswer!" and answer_part(shown) == "Answer!"

    # Case B: reply cut inside reasoning
    cut = m.render(e, [M_OPEN, 5, 6])
    assert cut == "<think>\nstep1 step2\n</think>" and answer_part(cut) == ""
