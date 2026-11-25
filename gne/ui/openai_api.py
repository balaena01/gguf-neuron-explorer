"""OpenAI 互換の /v1/chat/completions(本体設計 §6.15、`gne serve --openai`)。

位置別ステアリング(when)は control vector の GGUF では表せないので、ほかのアプリから使えるように
UI サーバに最小限の OpenAI 互換 API を同居させる。リクエストの `gne`(OpenAI の SDK では extra_body={"gne": {...}})で
レシピと when を渡す:

    {"model": "...", "messages": [...], "max_tokens": 256, "stream": true,
     "gne": {"recipe": "evil" | {"units": ["14:8949:+1.0"], "dose_unit": "rel", "when": "gen"},
             "units": ["14:8949:+1.0"], "scale": 0.8, "when": "gen", "ablate": "evil@10:0.5"}}

生成は既定で greedy。temperature > 0 か、top_p・top_k・min_p・presence_penalty・seed のどれかを送るとサンプリング
(llama.cpp と同じ順番)。レシピに sampling があれば、何も送らなくてもその値でサンプリングする。送らなかった値は
レシピの sampling、無ければ llama-server の既定(top_k 40・top_p 0.95・min_p 0.05・presence_penalty 0・temperature 0.8)、
seed は乱数。tools・logprobs・n は扱わない。GPU は UI のチャットと同じ調停を通る。
"""

from __future__ import annotations

import codecs
import json
import queue
import threading
import time
import uuid

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from ..steer import GneError, Recipe

MAX_TOKENS_DEFAULT = 512


def _content(content):
    """音声の部品(input_audio)があれば、文と base64 の音声の部品だけを残したリストのまま渡す(media.py が読む)。"""
    from ..media import http_content
    return http_content(content)


def _text(content) -> str:
    """content は文字列か、[{type: "text", text: ...}, ...]。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in (None, "text"))
    return "" if content is None else str(content)


def _messages(body: dict) -> list[dict]:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise GneError("BAD_ARGS", "messages がありません")
    out = []
    for m in msgs:
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant"):
            raise GneError("BAD_ARGS", f"role={role!r} は扱えません(system / user / assistant)")
        out.append({"role": role, "content": _content(m.get("content")) if role == "user" else _text(m.get("content"))})
    return out


def sampling_from(body: dict, recipe: Recipe | None = None):
    """リクエストのサンプリングの値 → Sampling(None = greedy)。値が無ければレシピの sampling、それも無ければ greedy。
    送った値はレシピの値より優先し、足りない値はレシピの値(無ければ llama-server の既定)で埋める。"""
    from ..engine import Sampling
    from ..steer import sampling_values
    keys = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "seed", "dry_multiplier", "dry_base", "dry_allowed_length")
    given = {k: body[k] for k in keys if body.get(k) is not None}
    base = recipe.sampling if recipe is not None else None
    if not given and base is None:
        return None
    try:
        if set(given) == {"temperature"} and float(given["temperature"]) <= 0:
            return None
    except (TypeError, ValueError) as e:
        raise GneError("BAD_ARGS", f"サンプリングの値が読めません: {e}") from e
    vals = sampling_values(given, base=base)
    seed = vals.pop("seed", None)
    return Sampling(**vals, seed=seed if seed is not None else int.from_bytes(uuid.uuid4().bytes[:4], "little"))


def resolve_recipe(session, g: dict) -> tuple[Recipe | None, str]:
    """body["gne"] からレシピと when を決める。レシピが無ければ (None, "all")。"""
    rec, units, ablate = g.get("recipe"), g.get("units"), g.get("ablate")
    r = None
    if isinstance(rec, str) and rec:
        r = session.recipe(path=session.recipe_path(rec), ablate=ablate)
    elif isinstance(rec, dict):
        us = rec.get("units") or []
        specs = [u if isinstance(u, str) else f"{u['layer']}:{u['neuron']}:{float(u['dose']):+g}" for u in us]
        r = session.recipe(units=specs or None, dose_unit=rec.get("dose_unit"), name=rec.get("name"), when=rec.get("when"),
                           ablate=rec.get("ablate") or ablate)
    elif units or ablate:
        r = session.recipe(units=list(units) if units else None, ablate=ablate)
    elif rec is not None:
        raise GneError("BAD_ARGS", "gne.recipe はレシピ名か {units: [...]} です")
    if r is not None and g.get("scale") not in (None, 1, 1.0):
        r = r.scaled(float(g["scale"]))
    when = g.get("when") or (r.when if r is not None else "all")
    return r, when


def _err(e: GneError, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": {"message": e.message + (f"({e.hint})" if e.hint else ""), "type": "invalid_request_error",
                                   "code": e.code}}, status_code=status)


def register(app: FastAPI, session, live) -> None:
    model_id = session.meta.model_id

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "gne"}]}

    @app.post("/v1/chat/completions")
    def completions(body: dict = Body(...)):
        try:
            msgs = _messages(body)
            recipe, when = resolve_recipe(session, body.get("gne") or {})
            from ..when import parse_when
            w = parse_when(when)
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or MAX_TOKENS_DEFAULT)
            if not 1 <= max_tokens <= 4096:
                raise GneError("BAD_ARGS", "max_tokens は 1〜4096 です")
            sampling = sampling_from(body, recipe)
            from ..chat import effort_value              # reasoning_effort(OpenAI と同じ名前)。テンプレートが使うときだけ
            from ..think import template_thinks
            ink = getattr(getattr(session, "weights", None), "inkling", None) is not None
            think_on, think_eff = False, None
            if not ink and template_thinks(session.engine.chat_template):
                # <think> の形のモデル: 要求の enable_thinking(chat_template_kwargs か直下)に従い、無ければモデルの既定(think.py)
                kw = body.get("chat_template_kwargs") or {}
                want = kw.get("enable_thinking", body.get("enable_thinking")) if isinstance(kw, dict) else body.get("enable_thinking")
                eff_req = (kw.get("reasoning_effort") if isinstance(kw, dict) else None) or body.get("reasoning_effort")
                think_on, think_eff = session.think_mode(None if want is None else bool(want), eff_req if want is not False else None)
                effort = None
            else:
                effort = effort_value(session.engine.chat_template, body.get("reasoning_effort"), strict=False)   # 使わないモデルでは無視
        except GneError as e:
            return _err(e)
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
        q: queue.Queue = queue.Queue()
        stop = threading.Event()

        def work():
            from ..when import generate_when
            try:
                with live.arbiter.interactive():
                    e = session.engine
                    vecs = session.vectors(recipe)[0] if recipe is not None else None
                    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    # Inkling 2・思考あり: 思考(reasoning)は reasoning_content、回答は content に分ける(llama-server と同じ分け方)
                    from ..think import reply_marks
                    marks = reply_marks(session, think_on) if (ink or think_on) else None

                    def cb(_si, tok):
                        if stop.is_set():
                            raise _Stopped()
                        if marks is not None and marks.piece(tok) is not None:
                            tail = dec.decode(b"", final=True)
                            if tail:
                                q.put(("delta", tail, "content" if marks.open else "reasoning_content"))
                            return
                        piece = dec.decode(e.token_bytes(tok))
                        if piece:
                            q.put(("delta", piece, "reasoning_content" if marks is not None and marks.open else "content"))
                    try:
                        with e.with_template_vars(reasoning_effort=effort), e.thinking(think_on if not ink else None, think_eff):
                            r, info = generate_when(e, e.steer_ctx(), msgs, vecs, w, max_tokens=max_tokens, on_token=cb,
                                                    lora=session.lora_for(recipe), sampling=sampling)
                    except _Stopped:
                        q.put(("end", None))
                        return
                    tail = dec.decode(b"", final=True)
                    if tail:
                        q.put(("delta", tail, "reasoning_content" if marks is not None and marks.open else "content"))
                    text, reasoning = r.text, None
                    if marks is not None:
                        from ..inkling import THINK_OPEN, answer_part
                        shown = marks.render(e, r.token_ids)
                        text = answer_part(shown)
                        if shown.startswith(THINK_OPEN):
                            reasoning = shown[len(THINK_OPEN):].split("\n</think>", 1)[0]
                    q.put(("end", {"finish": "stop" if r.finish == "eog" else "length", "text": text, "reasoning": reasoning,
                                   "usage": {"prompt_tokens": info["n_prompt"], "completion_tokens": r.n_gen,
                                             "total_tokens": info["n_prompt"] + r.n_gen},
                                   "gne": {"recipe": recipe.to_dict() if recipe else None, "when": info,
                                           "sampling": None if sampling is None else sampling.to_dict()}}))
            except GneError as ex:
                q.put(("error", ex))
            except Exception as ex:  # noqa: BLE001
                q.put(("error", GneError("INTERNAL", f"{type(ex).__name__}: {ex}")))

        th = threading.Thread(target=work, name=f"gne-openai-{cid}", daemon=True)
        th.start()
        if not body.get("stream"):
            while True:
                item = q.get()
                kind, x = item[0], item[1]
                if kind == "error":
                    return _err(x, 500 if x.code == "INTERNAL" else 400)
                if kind == "end":
                    break
            msg = {"role": "assistant", "content": x["text"]}
            if x.get("reasoning") is not None:
                msg["reasoning_content"] = x["reasoning"]
            return {"id": cid, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": msg,
                                 "finish_reason": x["finish"]}],
                    "usage": x["usage"], "gne": x["gne"]}

        def chunk(delta: dict, finish=None) -> str:
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(d, ensure_ascii=False)}\n\n"

        def events():
            yield chunk({"role": "assistant", "content": ""})
            try:
                while True:
                    if live.closing.is_set():         # サーバを止める: 生成を止めて配信を閉じる(トークンが流れていても)
                        break
                    try:
                        item = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    kind, x = item[0], item[1]
                    if kind == "delta":
                        yield chunk({item[2]: x})
                    elif kind == "error":
                        yield f"data: {json.dumps({'error': {'message': x.message, 'code': x.code}}, ensure_ascii=False)}\n\n"
                        break
                    else:
                        yield chunk({}, finish=(x or {}).get("finish", "stop"))
                        break
                yield "data: [DONE]\n\n"
            finally:
                stop.set()                         # 接続が切れたら生成も止める
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


class _Stopped(Exception):
    pass
