"""Layer 7a tests: HTTP server routes, SSE streaming, include_usage, ignore_eos, abort frees pages."""

import json
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
import uvicorn

from inference_ladder.config import EngineConfig
from inference_ladder.engine import Engine
from inference_ladder.model.config import MODEL_ID
from inference_ladder.server import Detokenizer, EngineThread, create_app
from tests.helpers import EOS_IDS, FakeRunner

N_PAGES = 64


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sse_messages(response) -> list:
    out = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def vllm_body(**extra) -> dict:
    base = {"model": MODEL_ID, "prompt": [10, 11], "max_tokens": 5, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "ignore_eos": False}
    return base | extra


@pytest.fixture(scope="module")
def server(tokenizer):
    cfg = EngineConfig(n_pages=N_PAGES, page_size=16, max_len=1024, max_batch_size=8, token_budget=256,
                       attn_backend="gather", cuda_graphs=False, overlap=True, compile=False)
    engine = Engine(FakeRunner(n_pages=N_PAGES, step_delay=0.005), cfg, EOS_IDS)
    et = EngineThread(engine)
    et.thread.start()
    app = create_app(et, tokenizer, MODEL_ID)
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield SimpleNamespace(url=url, engine=engine)
    srv.should_exit = True
    t.join(timeout=5)


def test_health_and_models_endpoints(server):
    assert httpx.get(f"{server.url}/health", timeout=10).json() == {"status": "ok"}
    models = httpx.get(f"{server.url}/v1/models", timeout=10).json()
    assert models["data"][0]["id"] == MODEL_ID


def test_completions_sse_with_include_usage(server, tokenizer):
    with httpx.stream("POST", f"{server.url}/v1/completions", json=vllm_body(), timeout=30) as response:
        messages = sse_messages(response)
    *chunks, usage, done = messages
    assert done == "[DONE]"
    assert [c["object"] for c in chunks] == ["text_completion"] * 5
    assert [c["choices"][0]["finish_reason"] for c in chunks] == [None] * 4 + ["length"]
    assert "".join(c["choices"][0]["text"] for c in chunks) == tokenizer.decode([12, 13, 14, 15, 16])
    assert usage["choices"] == [] and usage["usage"] == {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7}


def test_non_streamed_and_eos_vs_ignore_eos(server, tokenizer):
    reply = httpx.post(f"{server.url}/v1/completions", json=vllm_body(prompt="Hello", max_tokens=4, stream=False),
                       timeout=30).json()
    prompt_ids = tokenizer.encode("Hello")
    assert reply["choices"][0]["text"] == tokenizer.decode([prompt_ids[-1] + i for i in range(1, 5)])
    assert reply["choices"][0]["finish_reason"] == "length"

    eos_stop = httpx.post(f"{server.url}/v1/completions",
                          json=vllm_body(prompt=[151643, 151644], max_tokens=6, stream=False, ignore_eos=False),
                          timeout=30).json()
    assert eos_stop["choices"][0]["finish_reason"] == "stop" and eos_stop["usage"]["completion_tokens"] == 1

    eos_ign = httpx.post(f"{server.url}/v1/completions",
                         json=vllm_body(prompt=[151643, 151644], max_tokens=4, stream=False, ignore_eos=True),
                         timeout=30).json()
    assert eos_ign["choices"][0]["finish_reason"] == "length" and eos_ign["usage"]["completion_tokens"] == 4


def test_chat_completions_streamed_and_non_streamed(server):
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0}
    whole = httpx.post(f"{server.url}/v1/chat/completions", json=body, timeout=30).json()
    assert whole["object"] == "chat.completion" and whole["choices"][0]["message"]["role"] == "assistant"
    assert whole["usage"]["completion_tokens"] == 3
    with httpx.stream("POST", f"{server.url}/v1/chat/completions", json=body | {"stream": True}, timeout=30) as r:
        *chunks, done = sse_messages(r)
    assert done == "[DONE]" and len(chunks) == 3
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == whole["choices"][0]["message"]["content"]


def test_too_long_refused_with_400(server):
    resp = httpx.post(f"{server.url}/v1/completions", json=vllm_body(prompt=[5], max_tokens=5000), timeout=30)
    assert resp.status_code == 400


def test_client_abort_frees_kv_pages(server):
    body = vllm_body(prompt=list(range(1, 40)), max_tokens=900, ignore_eos=True)
    with httpx.stream("POST", f"{server.url}/v1/completions", json=body, timeout=30) as response:
        lines = response.iter_lines()
        for _ in range(6):
            next(lines)
    blocks = server.engine.scheduler.blocks
    deadline = time.time() + 3.0
    while (blocks.n_free < N_PAGES or server.engine.live) and time.time() < deadline:
        time.sleep(0.02)
    assert blocks.n_free == N_PAGES and not server.engine.live


def test_detokenizer_never_splits_multibyte_chars(tokenizer):
    text = "Hello 世界 🚀 done"
    ids = tokenizer.encode(text)
    detok = Detokenizer(tokenizer, prompt_ids=[])
    deltas = [detok.add(i) for i in ids]
    assert "".join(deltas) == tokenizer.decode(ids) and not any("\ufffd" in d for d in deltas)


@pytest.mark.slow
def test_gpu_server_sse_usage_and_greedy_answer(make_engine, tokenizer):
    """Real Qwen3-0.6B GPU engine behind FastAPI: SSE streaming, include_usage, and sensible output."""
    engine = make_engine(max_batch_size=4, token_budget=256)
    et = EngineThread(engine)
    et.thread.start()
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(et, tokenizer, MODEL_ID), host="127.0.0.1", port=port,
                                        log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        body = vllm_body(prompt="The capital of France is", max_tokens=8, ignore_eos=True)
        with httpx.stream("POST", f"{url}/v1/completions", json=body, timeout=60) as resp:
            *chunks, usage, done = sse_messages(resp)
        assert done == "[DONE]" and len(chunks) == 8
        assert "Paris" in "".join(c["choices"][0]["text"] for c in chunks)
        assert usage["usage"]["completion_tokens"] == 8
        assert engine.scheduler.blocks.n_free == engine.runner.n_pages
    finally:
        srv.should_exit = True
        t.join(timeout=5)
