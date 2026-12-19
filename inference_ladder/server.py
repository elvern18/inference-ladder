"""OpenAI-compatible FastAPI server around Engine: /v1/completions, /v1/chat/completions, SSE, abort.

    HF_HUB_OFFLINE=1 .venv/bin/python -m inference_ladder.server --port 8000

Engine runs exclusively on one dedicated thread (`EngineThread`) fed by a command queue;
FastAPI/uvicorn handles HTTP/SSE on the asyncio event loop, receiving tokens via per-request queues.
"""

import argparse
import asyncio
import json
import os
import queue
import threading
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Callable

import uvicorn
from fastapi import FastAPI, Request as HttpRequest
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

from .config import config_from
from .engine import Engine, load_engine
from .model.config import find_model_dir
from .request import Request, TokenEvent


class EngineThread:
    """
    Own and step the Engine on one dedicated thread 
    (no locks around engine state)
    """

    def __init__(self, engine: Engine):
        """call `thread.start()` to begin serving"""
        self.engine = engine
        self.commands: queue.Queue = queue.Queue()
        self.sinks: dict[str, Callable] = {}
        self.thread = threading.Thread(target=self.run, name="engine", daemon=True)

    def submit(self, req: Request, sink: Callable) -> None:
        """queue a request, 
        `sink` receives each TokenEvent (or ValueError if refused)"""
        self.commands.put(("add", req, sink))

    def abort(self, req_id: str) -> None:
        """Queue cancellation so KV pages are freed at the next step boundary."""
        self.commands.put(("abort", req_id, None))

    def run(self) -> None:
        """
        drain queued commands, step the engine, and deliver emitted tokens
        fail loudly on crash
        """
        try:
            while True:
                self.take_commands(wait=not self.engine.has_unfinished())
                if self.engine.has_unfinished():
                    for event in self.engine.step():
                        self.deliver(event)
        except Exception:
            traceback.print_exc()
            os._exit(1)

    def take_commands(self, wait: bool) -> None:
        """Apply all queued commands; block when idle to avoid spinning."""
        if wait:
            self.apply(*self.commands.get())
        while not self.commands.empty():
            self.apply(*self.commands.get_nowait())

    def apply(self, kind: str, item, sink) -> None:
        """Execute one add or abort command on the engine thread."""
        if kind == "abort":
            self.sinks.pop(item, None)
            self.engine.abort(item)
            return
        try:
            self.engine.add_request(item)
        except ValueError as error:
            sink(error)
            return
        self.sinks[item.req_id] = sink

    def deliver(self, event: TokenEvent) -> None:
        """Forward a TokenEvent to its request's sink; drop the sink once finished."""
        sink = self.sinks.pop(event.req_id) if event.finished else self.sinks.get(event.req_id)
        if sink is not None:
            sink(event)


class Detokenizer:
    """Incremental UTF-8-safe detokenizer holding back incomplete multi-byte characters ('\ufffd')."""

    def __init__(self, tokenizer, prompt_ids: list[int]):
        """Seed a 6-token context window from the prompt tail for spacing accuracy."""
        self.tokenizer = tokenizer
        self.ids = list(prompt_ids[-6:])
        self.prefix_offset = 0
        self.read_offset = len(self.ids)

    def add(self, token_id: int) -> str:
        """Append one token and return any newly completed UTF-8 text ('' while incomplete)."""
        self.ids.append(token_id)
        decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=True)  # noqa: E731
        before = decode(self.ids[self.prefix_offset:self.read_offset])
        after = decode(self.ids[self.prefix_offset:])
        if after.endswith("\ufffd") or len(after) <= len(before):
            return ""
        self.prefix_offset, self.read_offset = self.read_offset, len(self.ids)
        return after[len(before):]


class Reply:
    """Format OpenAI-shaped completion / chat-completion SSE chunks and whole responses."""

    def __init__(self, req: Request, model: str, chat: bool, eos_ids: tuple[int, ...], detok: Detokenizer):
        self.req, self.model, self.chat, self.eos_ids, self.detok = req, model, chat, eos_ids, detok
        self.created = int(time.time())
        self.text, self.n_tokens, self.finish_reason = "", 0, None

    def chunk(self, event: TokenEvent) -> dict:
        """Build one streamed chunk for `event` and update accumulated text and finish_reason."""
        self.n_tokens += 1
        delta = self.detok.add(event.token_id)
        self.text += delta
        if event.finished:
            stopped = event.token_id in self.eos_ids and not self.req.ignore_eos
            self.finish_reason = "stop" if stopped else "length"
        if self.chat:
            content = {"role": "assistant", "content": delta} if self.n_tokens == 1 else {"content": delta}
            choice = {"index": 0, "delta": content, "logprobs": None, "finish_reason": self.finish_reason}
            return self.envelope("chat.completion.chunk", [choice])
        choice = {"index": 0, "text": delta, "logprobs": None, "finish_reason": self.finish_reason}
        return self.envelope("text_completion", [choice])

    def usage(self) -> dict:
        """OpenAI usage dictionary."""
        n_prompt = len(self.req.prompt_ids)
        return {"prompt_tokens": n_prompt, "completion_tokens": self.n_tokens, "total_tokens": n_prompt + self.n_tokens}

    def usage_chunk(self) -> dict:
        """Final empty-choices chunk emitted when `stream_options.include_usage` is True."""
        kind = "chat.completion.chunk" if self.chat else "text_completion"
        return self.envelope(kind, []) | {"usage": self.usage()}

    def whole(self) -> dict:
        """Non-streamed JSON response body."""
        if self.chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": self.text},
                      "logprobs": None, "finish_reason": self.finish_reason}
            return self.envelope("chat.completion", [choice]) | {"usage": self.usage()}
        choice = {"index": 0, "text": self.text, "logprobs": None, "finish_reason": self.finish_reason}
        return self.envelope("text_completion", [choice]) | {"usage": self.usage()}

    def envelope(self, kind: str, choices: list) -> dict:
        return {"id": self.req.req_id, "object": kind, "created": self.created, "model": self.model, "choices": choices}


def sse(data: dict) -> str:
    """Format one server-sent event payload."""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def make_request(body: dict, prompt_ids: list[int], chat: bool, max_len: int) -> Request:
    """Translate an OpenAI request dict into an engine Request."""
    default = max_len - len(prompt_ids) if chat else 16
    return Request(
        req_id=f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}",
        prompt_ids=list(prompt_ids),
        max_tokens=body.get("max_tokens") or body.get("max_completion_tokens") or default,
        ignore_eos=bool(body.get("ignore_eos", False)),
        temperature=float(body.get("temperature", 1.0)),
        top_p=float(body.get("top_p", 1.0)),
        seed=body.get("seed"),
    )


async def stream_response(reply: Reply, events: asyncio.Queue, engine_thread: EngineThread,
                          include_usage: bool) -> AsyncIterator[str]:
    """Yield SSE token chunks, optional final usage chunk, and [DONE]; abort on client hang-up."""
    finished = False
    try:
        while not finished:
            event = await events.get()
            if isinstance(event, ValueError):
                yield sse({"error": {"message": str(event), "type": "BadRequestError", "code": 400}})
                break
            finished = event.finished
            yield sse(reply.chunk(event))
        if include_usage and finished:
            yield sse(reply.usage_chunk())
        yield "data: [DONE]\n\n"
    finally:
        if not finished:
            engine_thread.abort(reply.req.req_id)


async def collect_response(reply: Reply, events: asyncio.Queue, engine_thread: EngineThread, http: HttpRequest):
    """Collect all tokens for a non-streamed request while polling for client disconnect."""
    while True:
        try:
            event = await asyncio.wait_for(events.get(), timeout=0.5)
        except asyncio.TimeoutError:
            if await http.is_disconnected():
                engine_thread.abort(reply.req.req_id)
                return JSONResponse({"error": "client disconnected"}, status_code=499)
            continue
        if isinstance(event, ValueError):
            return JSONResponse({"error": {"message": str(event), "code": 400}}, status_code=400)
        reply.chunk(event)
        if event.finished:
            return reply.whole()


async def serve_request(body: dict, prompt_ids: list[int], http: HttpRequest, chat: bool,
                        engine_thread: EngineThread, tokenizer, model_name: str):
    """Validate lengths, submit to EngineThread, and return StreamingResponse or JSON dict."""
    engine = engine_thread.engine
    req = make_request(body, prompt_ids, chat, engine.config.max_len)
    if len(prompt_ids) + req.max_tokens > engine.config.max_len:
        msg = f"prompt ({len(prompt_ids)} tokens) + max_tokens ({req.max_tokens}) exceed {engine.config.max_len}"
        return JSONResponse({"error": {"message": msg, "type": "BadRequestError", "code": 400}}, 400)
    events: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    engine_thread.submit(req, lambda ev: loop.call_soon_threadsafe(events.put_nowait, ev))
    reply = Reply(req, model_name, chat, engine.eos_ids, Detokenizer(tokenizer, prompt_ids))
    if body.get("stream"):
        usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return StreamingResponse(stream_response(reply, events, engine_thread, usage), media_type="text/event-stream")
    return await collect_response(reply, events, engine_thread, http)


def create_app(engine_thread: EngineThread, tokenizer, model_name: str) -> FastAPI:
    """Create the OpenAI-compatible FastAPI app serving /health, /v1/models, and completion routes."""
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> dict:
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "inference-ladder"}]}

    @app.post("/v1/completions")
    async def completions(body: dict, http: HttpRequest):
        prompt = body["prompt"]
        ids = prompt if isinstance(prompt, list) else tokenizer.encode(prompt)
        return await serve_request(body, ids, http, False, engine_thread, tokenizer, model_name)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: dict, http: HttpRequest):
        kwargs = body.get("chat_template_kwargs") or {}
        ids = tokenizer.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=True,
                                            return_dict=True, **kwargs)["input_ids"]
        return await serve_request(body, ids, http, True, engine_thread, tokenizer, model_name)

    return app


def main() -> None:
    """Load the engine, start EngineThread, and serve HTTP until terminated."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="EngineConfig overrides")
    args = parser.parse_args()
    config = config_from(args.set)
    engine = load_engine(config)
    tokenizer = AutoTokenizer.from_pretrained(find_model_dir(config.model_id), local_files_only=True)
    engine_thread = EngineThread(engine)
    engine_thread.thread.start()
    app = create_app(engine_thread, tokenizer, config.model_id)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()