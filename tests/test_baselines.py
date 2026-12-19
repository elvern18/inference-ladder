"""Baseline & ladder tests: naive.py & contiguous_kv.py HF greedy parity + bench/ladder.py smoke."""

import random

import pytest
import torch

from bench.baselines.contiguous_kv import ContiguousKVCache, build_contiguous_engine, slot_bytes
from bench.baselines.naive import build_naive_engine
from bench.driver import RequestRecord, drive, drive_closed
from bench.ladder import LADDER, format_summary, select_steps
from bench.metrics import median_over_seeds, summarize
from bench.workloads import poisson_arrivals, random_requests, shared_prefix_requests, timed
from inference_ladder.config import EngineConfig
from inference_ladder.engine import Engine
from inference_ladder.model.config import ModelConfig
from tests.helpers import EOS_IDS, FakeRunner, run_with_arrivals
from tests.reference import judge_all


def test_ladder_step_selection_and_summary_formatting():
    default_steps = select_steps(None, include_http=False)
    assert len(default_steps) == 11 and default_steps[0].name == "bandwidth" and default_steps[-1].name == "compile"
    full_steps = select_steps(None, include_http=True)
    assert len(full_steps) == 12 and full_steps[-1].name == "http-race"
    subset = select_steps(["naive", "triton-paged"], include_http=False)
    assert [s.name for s in subset] == ["naive", "triton-paged"]
    with pytest.raises(ValueError, match="unknown steps"):
        select_steps(["nonexistent"], include_http=False)

    md = format_summary({"bandwidth": {"median_gbps": 480.0, "decode_step_bytes": 1192097792,
                                       "floor_ms_per_step": 2.48, "floor_ms_at_spec_504": 2.37}},
                        {"gpu": "RTX 4070", "driver": "610", "torch": "2.14", "triton": "3.8",
                         "calibration": {"launch_us": 5.0, "copy_gbps": 480.0, "matmul_tflops": 70.0}},
                        seeds=[0], quick=True)
    assert "480.0 GB/s" in md and "2.48 ms/tok" in md and len(LADDER) == 12


def test_bench_driver_and_metrics_on_cpu_engine():
    cfg = EngineConfig(n_pages=32, page_size=4, max_len=64, max_batch_size=4, token_budget=32,
                       attn_backend="gather", cuda_graphs=False, overlap=False, compile=False)
    eng = Engine(FakeRunner(n_pages=32), cfg, EOS_IDS)
    reqs = shared_prefix_requests(random.Random(0), 6, prefix_len=8, input_len=4, output_len=5)
    recs, dur = drive(eng, timed(reqs, poisson_arrivals(random.Random(0), 6, float("inf"))))
    s = summarize(recs, dur)
    assert s["completed"] == 6 and s["output_tokens"] == 30 and s["peak_decoding"] >= 1
    med = median_over_seeds([s, s])
    assert med["output_tokens"] == 30

    eng2 = Engine(FakeRunner(n_pages=32), cfg, EOS_IDS)
    recs2, _ = drive_closed(eng2, random_requests(random.Random(1), 4, 6, 3), concurrency=2)
    assert len(recs2) == 4 and all(len(r.token_times) == 3 for r in recs2)
    assert RequestRecord(0, 4, 0.0, [0.1, 0.2, 0.3]).tpot == pytest.approx(0.1)


def test_contiguous_kv_slot_sizing():
    cfg = ModelConfig(vocab_size=151936, hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                      num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
                      rope_theta=1_000_000.0, max_position_embeddings=40960, tie_word_embeddings=True)
    assert slot_bytes(cfg, 4096, torch.bfloat16) == 448 * 2**20  # 448 MiB per 4096-token slot
    tiny = ModelConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
                       rope_theta=10_000.0, max_position_embeddings=64, tie_word_embeddings=True)
    cache = ContiguousKVCache(tiny, n_slots=2, max_len=16, dtype=torch.float32, device=torch.device("cpu"))
    assert cache.describe()["n_slots"] == 2 and cache.describe()["tokens"] == 32


@pytest.mark.slow
def test_naive_baseline_matches_hf_greedy(model_bf16, model_dir, greedy_requests, hf_greedy_ref):
    cfg = EngineConfig(max_batch_size=4, attn_backend="gather", cuda_graphs=False, overlap=False, compile=False)
    eng = build_naive_engine(model_bf16, model_dir, cfg)
    got = run_with_arrivals(eng, greedy_requests, up_front=4, every=3)
    report = judge_all(got, hf_greedy_ref)
    print(f"naive baseline: {report.summary()}")
    assert report.fail == 0, "\n".join(report.lines)


@pytest.mark.slow
def test_contiguous_kv_baseline_matches_hf_greedy(model_bf16, model_dir, greedy_requests, hf_greedy_ref):
    cfg = EngineConfig(max_batch_size=4, attn_backend="gather", cuda_graphs=False, overlap=False, compile=False)
    eng = build_contiguous_engine(model_bf16, model_dir, cfg, n_slots=4)
    got = run_with_arrivals(eng, greedy_requests, up_front=4, every=3)
    report = judge_all(got, hf_greedy_ref)
    print(f"contiguous_kv baseline: {report.summary()}")
    assert report.fail == 0, "\n".join(report.lines)
    assert len(eng.free_slots) == 4
