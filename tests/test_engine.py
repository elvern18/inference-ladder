"""Layer 5b tests: Engine end-to-end on CPU (FakeRunner) and GPU greedy parity vs HF (gather & triton)."""

import pytest

from inference_ladder.config import EngineConfig
from inference_ladder.engine import Engine
from inference_ladder.request import Request
from tests.helpers import EOS_IDS, FakeRunner, run_with_arrivals
from tests.reference import judge_all


def make_cpu_engine(**overrides) -> Engine:
    defaults = dict(n_pages=16, page_size=4, max_len=64, max_batch_size=4, token_budget=12,
                    attn_backend="gather", cuda_graphs=False, overlap=False, compile=False)
    cfg = EngineConfig(**(defaults | overrides))
    return Engine(FakeRunner(n_pages=cfg.n_pages), cfg, EOS_IDS)


@pytest.mark.parametrize("static_batch", [False, True])
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_engine_cpu_staggered_and_preemption(static_batch, prefix_caching):
    eng = make_cpu_engine(static_batch=static_batch, prefix_caching=prefix_caching, n_pages=6, token_budget=6)
    reqs = [
        Request("r0", [1, 2, 3, 4, 5, 6], max_tokens=5, ignore_eos=True),
        Request("r1", [1, 2, 3, 4, 9, 10], max_tokens=4, ignore_eos=True),
        Request("r2", [20, 21, 22, 23, 24], max_tokens=3, ignore_eos=True),
    ]
    out = run_with_arrivals(eng, reqs, up_front=2, every=2)
    assert out["r0"] == [7, 8, 9, 10, 11]
    assert out["r1"] == [11, 12, 13, 14]
    assert out["r2"] == [25, 26, 27]
    assert eng.scheduler.blocks.n_free == 6 and not eng.live


def test_engine_rejects_oversized_and_abort_frees_pages():
    eng = make_cpu_engine(n_pages=4, page_size=4, max_len=16)
    with pytest.raises(ValueError, match="exceed"):
        eng.add_request(Request("big", list(range(15)), max_tokens=4))
    eng.add_request(Request("a", [1, 2, 3, 4, 5], max_tokens=10, ignore_eos=True))
    eng.step()
    assert eng.scheduler.blocks.n_free < 4
    eng.abort("a")
    assert eng.scheduler.blocks.n_free == 4 and not eng.has_unfinished()


@pytest.mark.slow
@pytest.mark.parametrize("label,flags", [
    ("paged+gather+static", dict(static_batch=True, token_budget=1_000_000, attn_backend="gather",
                                 prefix_caching=False, cuda_graphs=False, overlap=False, compile=False)),
    ("paged+gather+chunked", dict(static_batch=False, max_batch_size=8, token_budget=64, attn_backend="gather",
                                  prefix_caching=False, cuda_graphs=False, overlap=False, compile=False)),
    ("paged+triton+chunked", dict(static_batch=False, max_batch_size=8, token_budget=64, attn_backend="triton",
                                  prefix_caching=False, cuda_graphs=False, overlap=False, compile=False)),
    ("paged+triton+prefix", dict(static_batch=False, max_batch_size=8, token_budget=64, attn_backend="triton",
                                 prefix_caching=True, cuda_graphs=False, overlap=False, compile=False)),
])
def test_engine_greedy_matches_hf_across_core_flags(make_engine, greedy_requests, hf_greedy_ref, label, flags):
    eng = make_engine(**flags)
    got = run_with_arrivals(eng, greedy_requests, up_front=4, every=3)
    report = judge_all(got, hf_greedy_ref)
    print(f"{label}: {report.summary()}")
    assert report.fail == 0, "\n".join(report.lines)
    if flags["prefix_caching"]:
        assert eng.scheduler.blocks.hit_tokens > 0
    assert eng.scheduler.blocks.n_free == eng.runner.n_pages
