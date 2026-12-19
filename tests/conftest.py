"""Shared pytest fixtures: local Qwen3-0.6B path, tokenizer, HF caches, and model/engine factories."""

import gc

import pytest
import torch
import transformers

from inference_ladder.model.config import find_model_dir
from inference_ladder.model.loader import load_model
from tests.reference import cached, hf_greedy, hf_logits, hf_model

SHORT_PROMPTS = {
    "france": "The capital of France is",
    "code": "def fibonacci(n):",
    "moon": "In 1969, the first humans",
}


@pytest.fixture(scope="session")
def model_dir():
    """Local Hugging Face snapshot folder for Qwen/Qwen3-0.6B."""
    return find_model_dir()


@pytest.fixture(scope="session")
def tokenizer(model_dir):
    """Offline Qwen3 tokenizer (used only in tests and server.py)."""
    return transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


@pytest.fixture(scope="session")
def short_prompts(tokenizer) -> dict[str, list[int]]:
    """Three short prompts encoded as token ids for logits and 32-token greedy checks."""
    return {name: tokenizer.encode(text) for name, text in SHORT_PROMPTS.items()}


@pytest.fixture(scope="session")
def hf_short(model_dir, short_prompts) -> dict:
    """Cached HF logits and 32-token greedy outputs (fp32 and bf16) for short_prompts."""
    def compute():
        result = {}
        for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            with hf_model(model_dir, dtype) as hf:
                result[name] = {k: hf_logits(hf, ids) for k, ids in short_prompts.items()}
                result[f"greedy32_{name}"] = {k: hf_greedy(hf, ids, 32, ignore_eos=True)
                                              for k, ids in short_prompts.items()}
        return result
    return cached("hf_short", {"prompts": short_prompts, "parts": "logits+greedy32, fp32+bf16"}, compute)


@pytest.fixture(scope="session")
def greedy_requests(tokenizer):
    """Standard 17-prompt greedy test suite (short, long, shared prefix, Chinese, chat EOS)."""
    from tests.prompts import greedy_requests as build_greedy_requests
    return build_greedy_requests(tokenizer)


@pytest.fixture(scope="session")
def hf_greedy_ref(model_dir, greedy_requests) -> dict:
    """Cached HF BF16 greedy tokens and top-2 logit gaps for greedy_requests."""
    key = [(r.req_id, r.prompt_ids, r.max_tokens, r.ignore_eos) for r in greedy_requests]

    def compute():
        with hf_model(model_dir, torch.bfloat16) as hf:
            return {r.req_id: hf_greedy(hf, r.prompt_ids, r.max_tokens, r.ignore_eos) for r in greedy_requests}
    return cached("hf_greedy", key, compute)


@pytest.fixture(scope="session")
def hf_greedy_ref_fp32(model_dir, greedy_requests) -> dict:
    """Cached HF float32 greedy tokens and top-2 logit gaps for greedy_requests."""
    key = [(r.req_id, r.prompt_ids, r.max_tokens, r.ignore_eos, "fp32") for r in greedy_requests]

    def compute():
        with hf_model(model_dir, torch.float32) as hf:
            return {r.req_id: hf_greedy(hf, r.prompt_ids, r.max_tokens, r.ignore_eos) for r in greedy_requests}
    return cached("hf_greedy_fp32", key, compute)


@pytest.fixture(scope="session")
def model_bf16(model_dir):
    """Shared GPU Qwen3-0.6B BF16 model loaded once per pytest session."""
    model = load_model(model_dir, torch.bfloat16)
    yield model
    del model
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def make_engine(model_bf16, model_dir):
    """Factory building a fresh Engine around the shared BF16 model (fast 256-page pool by default)."""
    from inference_ladder.config import EngineConfig
    from inference_ladder.engine import build_engine

    def make(**overrides):
        defaults = {"n_pages": 256, "graph_buckets": (1, 2, 4)}
        if overrides.get("attn_backend") == "gather" and "cuda_graphs" not in overrides:
            defaults["cuda_graphs"] = False
        return build_engine(model_bf16, model_dir, EngineConfig(**(defaults | overrides)))
    return make
