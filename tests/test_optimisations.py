"""Layer 6 tests: overlap scheduling (CPU + GPU), CUDA graphs, and torch.compile parity vs eager & HF."""

import pytest
import torch

from inference_ladder.config import EngineConfig
from inference_ladder.engine import Engine
from inference_ladder.request import Request
from inference_ladder.runner import resolve_placeholders
from tests.helpers import EOS_IDS, FakeRunner, run_with_arrivals
from tests.reference import judge_all


def test_resolve_placeholders_swaps_only_negative_sentinels():
    future = torch.tensor([500, 600, 700], dtype=torch.long)
    ids = torch.tensor([12, -1, 42, -3, -2], dtype=torch.long)
    assert resolve_placeholders(ids, future).tolist() == [12, 500, 42, 700, 600]


def test_overlap_matches_sync_including_eos_and_abort_on_cpu():
    reqs = [
        Request("eos", [151643, 151644], max_tokens=5),  # next token 151645 triggers EOS on step 1
        Request("len", [10, 11, 12], max_tokens=4, ignore_eos=True),
        Request("pre", [10, 11, 12, 99, 100], max_tokens=3, ignore_eos=True),
    ]
    sync_cfg = EngineConfig(n_pages=16, page_size=4, max_len=32, max_batch_size=4, token_budget=12,
                            attn_backend="gather", cuda_graphs=False, overlap=False, compile=False)
    ovlp_cfg = EngineConfig(n_pages=16, page_size=4, max_len=32, max_batch_size=4, token_budget=12,
                            attn_backend="gather", cuda_graphs=False, overlap=True, compile=False)
    sync_eng = Engine(FakeRunner(n_pages=16), sync_cfg, EOS_IDS)
    ovlp_eng = Engine(FakeRunner(n_pages=16), ovlp_cfg, EOS_IDS)
    out_sync = run_with_arrivals(sync_eng, reqs, up_front=2, every=1)
    out_ovlp = run_with_arrivals(ovlp_eng, reqs, up_front=2, every=1)
    assert out_ovlp == out_sync == {"eos": [151645], "len": [13, 14, 15, 16], "pre": [101, 102, 103]}
    assert ovlp_eng.scheduler.blocks.n_free == 16 and not ovlp_eng.has_unfinished()


def test_overlap_abort_while_in_flight_drops_pending_token_and_frees_pages():
    cfg = EngineConfig(n_pages=8, page_size=4, max_len=32, max_batch_size=4, token_budget=12,
                       attn_backend="gather", cuda_graphs=False, overlap=True, compile=False)
    eng = Engine(FakeRunner(n_pages=8), cfg, EOS_IDS)
    eng.add_request(Request("a", [1, 2, 3, 4], max_tokens=6, ignore_eos=True))
    assert eng.step() == []  # step 1 launched, token still in flight
    eng.abort("a")
    assert eng.step() == []  # in-flight token dropped silently
    assert eng.scheduler.blocks.n_free == 8 and not eng.has_unfinished()


@pytest.mark.slow
@pytest.mark.parametrize("label,flags", [
    ("cuda_graphs", dict(cuda_graphs=True, overlap=False, compile=False)),
    ("cuda_graphs+overlap", dict(cuda_graphs=True, overlap=True, compile=False)),
    ("cuda_graphs+overlap+compile", dict(cuda_graphs=True, overlap=True, compile=True)),
])
def test_speed_optimisations_match_hf_greedy(make_engine, greedy_requests, hf_greedy_ref, label, flags):
    eng = make_engine(max_batch_size=8, token_budget=64, **flags)
    got = run_with_arrivals(eng, greedy_requests, up_front=4, every=3)
    report = judge_all(got, hf_greedy_ref)
    print(f"{label}: {report.summary()}")
    assert report.fail == 0, "\n".join(report.lines)
    assert eng.scheduler.blocks.n_free == eng.runner.n_pages


@pytest.mark.slow
def test_compiled_logits_and_cuda_graph_match_eager(model_bf16, short_prompts):
    """Compiled ops match eager logits tightly (emulate_precision_casts=True)."""
    ids = torch.tensor([short_prompts["france"]], device="cuda")
    model_bf16.use_compiled(False)
    with torch.inference_mode():
        eager_logits = model_bf16.compute_logits(model_bf16(ids))
    model_bf16.use_compiled(True)
    with torch.inference_mode():
        comp_logits = model_bf16.compute_logits(model_bf16(ids))
    model_bf16.use_compiled(False)
    diff = (comp_logits - eager_logits).abs().max().item()
    print(f"compile vs eager BF16 max |logit diff| = {diff:.2e}")
    assert diff <= 0.125  # within 1 BF16 ULP
