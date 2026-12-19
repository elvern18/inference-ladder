"""Layer 4 tests: Triton paged-attention kernel vs PyTorch gather SDPA (prefill, decode, chunked)."""

import random
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch

from inference_ladder.kernels.paged_attention import paged_attention
from inference_ladder.model.attention import gather_attention, single_causal_sdpa

PAGE, KV_HEADS, HEADS, DIM = 16, 8, 16, 128


def make_random_case(n_requests: int, seed: int, mode: str = "mixed", device: str = "cuda",
                     dtype: torch.dtype = torch.bfloat16, n_pages: int = 512):
    """Build scattered page pools and per-request (q_len, context_len, block_table) tuples."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pool_k = torch.randn(n_pages, PAGE, KV_HEADS, DIM, device=device, dtype=dtype)
    pool_v = torch.randn_like(pool_k)
    free = list(range(n_pages))
    rng.shuffle(free)
    q_lens, contexts, tables = [], [], []
    for _ in range(n_requests):
        if mode == "decode":
            q_len, context = 1, rng.randint(1, 250)
        elif mode == "prefill":
            q_len = rng.randint(5, 80)
            context = q_len
        else:
            q_len = 1 if rng.random() < 0.5 else rng.randint(2, 48)
            context = rng.randint(q_len, 280)
        tables.append([free.pop() for _ in range(-(-context // PAGE))])
        q_lens.append(q_len)
        contexts.append(context)
    q = torch.randn(sum(q_lens), HEADS, DIM, device=device, dtype=dtype)
    return pool_k, pool_v, q, q_lens, contexts, tables


def run_gather_ref(pool_k, pool_v, q, q_lens, contexts, tables):
    """Run gather_attention over the same scattered pools."""
    page_ids = torch.tensor([p for t in tables for p in t], dtype=torch.long, device=q.device)
    gk = pool_k.index_select(0, page_ids).flatten(0, 1)
    gv = pool_v.index_select(0, page_ids).flatten(0, 1)
    cu_q = torch.tensor([0, *accumulate(q_lens)], dtype=torch.int32, device=q.device)
    cu_k = torch.tensor([0, *accumulate(len(t) * PAGE for t in tables)], dtype=torch.int32, device=q.device)
    lens = torch.tensor(contexts, dtype=torch.int32, device=q.device)
    batch = SimpleNamespace(cu_seq_q=cu_q, cu_seq_k=cu_k, context_lens=lens,
                            max_q=max(q_lens), max_context=max(contexts))
    return gather_attention(q, gk, gv, batch)


def run_triton(pool_k, pool_v, q, q_lens, contexts, tables):
    """Run our Triton paged_attention kernel over the scattered pools."""
    width = max(len(t) for t in tables)
    block_tables = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32, device=q.device)
    cu_q = torch.tensor([0, *accumulate(q_lens)], dtype=torch.int32, device=q.device)
    lens = torch.tensor(contexts, dtype=torch.int32, device=q.device)
    return paged_attention(q, pool_k, pool_v, block_tables, cu_q, lens, max(q_lens))


def test_gather_attention_matches_single_sdpa_on_cpu():
    """Verify gather_attention (CPU float32 path) matches per-request causal SDPA bit-for-bit."""
    pool_k, pool_v, q, q_lens, contexts, tables = make_random_case(4, seed=7, mode="mixed",
                                                                   device="cpu", dtype=torch.float32, n_pages=128)
    got = run_gather_ref(pool_k, pool_v, q, q_lens, contexts, tables)
    start = 0
    for q_len, ctx, tbl in zip(q_lens, contexts, tables):
        want = single_causal_sdpa(q[start:start + q_len], pool_k[tbl].flatten(0, 1)[:ctx],
                                  pool_v[tbl].flatten(0, 1)[:ctx])
        torch.testing.assert_close(got[start:start + q_len], want, atol=0, rtol=0)
        start += q_len


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["prefill", "decode", "mixed"])
@pytest.mark.parametrize("n_requests", [1, 8, 32])
def test_triton_kernel_matches_gather_bf16(mode, n_requests):
    pool_k, pool_v, q, q_lens, contexts, tables = make_random_case(n_requests, seed=n_requests + len(mode), mode=mode)
    got = run_triton(pool_k, pool_v, q, q_lens, contexts, tables)
    want_gather = run_gather_ref(pool_k, pool_v, q, q_lens, contexts, tables)
    diff = (got.float() - want_gather.float()).abs().max().item()
    assert diff < 2e-2, (mode, n_requests, diff)


@pytest.mark.slow
def test_triton_kernel_matches_gather_fp32_tightly():
    pool_k, pool_v, q, q_lens, contexts, tables = make_random_case(6, seed=11, mode="mixed", dtype=torch.float32)
    got = run_triton(pool_k, pool_v, q, q_lens, contexts, tables)
    want = run_gather_ref(pool_k, pool_v, q, q_lens, contexts, tables)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.slow
def test_triton_gqa_head_mapping():
    """Query heads 2h and 2h+1 must both read KV head h across scattered pages."""
    pool_k = torch.zeros(4, PAGE, KV_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    pool_v = torch.arange(KV_HEADS, device="cuda", dtype=torch.bfloat16)[None, None, :, None].expand(4, PAGE, KV_HEADS, DIM)
    q = torch.randn(1, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    out = run_triton(pool_k, pool_v.contiguous(), q, [1], [20], [[3, 1]])
    assert out[0, :, 0].tolist() == [h // 2 for h in range(HEADS)]
