"""Single-config benchmark CLI: serve, throughput, prefix, latency, or stall.

    .venv/bin/python -m bench.run serve --set compile=false --seeds 0
    .venv/bin/python -m bench.run throughput --engine naive --num-prompts 16 --seeds 0
"""

import argparse
import gc
import random
import sys
import time
from pathlib import Path

import torch

from bench.baselines.contiguous_kv import build_contiguous_engine
from bench.baselines.naive import build_naive_engine
from bench.calibrate import calibrate
from bench.driver import drive
from bench.env import capture_env, save_json
from bench.metrics import distribution_ms, median_over_seeds, summarize
from bench.workloads import poisson_arrivals, random_requests, shared_prefix_requests, timed
from inference_ladder.config import EngineConfig, config_from
from inference_ladder.engine import build_engine
from inference_ladder.model.config import find_model_dir
from inference_ladder.model.loader import load_model

DEFAULTS = {  # bench -> (rate, num_prompts, input_len, output_len)
    "serve": (1.8, 400, 1024, 128),
    "throughput": (float("inf"), 400, 1024, 128),
    "prefix": (8.0, 400, 128, 128),
    "latency": (None, 8, 128, 64),
    "stall": (None, 8, 128, 256),
}
LONG_PROMPT, LONG_ARRIVAL_S = 3072, 1.0


def warm_up(engine, input_len: int, seed: int) -> None:
    """Run one untimed warmup request so one-time kernel/allocator costs stay out of metrics."""
    request = random_requests(random.Random(seed + 1000), 1, input_len, 8, start_id=-1)[0]
    drive(engine, timed([request], [0.0]))


def run_online(engine, bench: str, rate: float, num_prompts: int, input_len: int, output_len: int,
               seed: int, prefix_len: int = 384) -> dict:
    """Run serve, throughput, or prefix workload at Poisson arrivals and return summary + per-request rows."""
    rng = random.Random(seed)
    if bench == "prefix":
        requests = shared_prefix_requests(rng, num_prompts, prefix_len, input_len, output_len)
    else:
        requests = random_requests(rng, num_prompts, input_len, output_len)
    arrivals = poisson_arrivals(rng, num_prompts, rate)
    warm_up(engine, input_len, seed)
    records, duration = drive(engine, timed(requests, arrivals))
    rows = [{"id": r.req_id, "prompt_len": r.prompt_len, "arrival_s": r.arrival, "n_out": len(r.token_times),
             "ttft_ms": r.ttft * 1000, "e2e_ms": r.e2e * 1000} for r in records]
    return {"summary": summarize(records, duration), "requests": rows}


def time_one_batch(engine, requests) -> list[float]:
    """Queue all requests at once and time every engine.step() until done (step 0 = prefill)."""
    for request in requests:
        engine.add_request(request)
    steps, last = [], time.perf_counter()
    while engine.has_unfinished():
        engine.step()
        now = time.perf_counter()
        steps.append(now - last)
        last = now
    return steps


def run_latency(engine, batch_size: int, input_len: int, output_len: int, runs: int, seed: int) -> dict:
    """Closed-loop batch latency benchmark with fresh prompts per run (no prefix reuse)."""
    rng = random.Random(seed)
    make_batch = lambda: random_requests(rng, batch_size, input_len, output_len)  # noqa: E731
    time_one_batch(engine, make_batch())  # warmup
    timings = [time_one_batch(engine, make_batch()) for _ in range(runs)]
    summary = {
        "batch_ms": distribution_ms([sum(r) for r in timings]),
        "prefill_ms": distribution_ms([r[0] for r in timings]),
        "decode_step_ms": distribution_ms([s for r in timings for s in r[1:]]),
    }
    return {"summary": summary, "steps_s": timings}


def run_stall(engine, num_bg: int, input_len: int, output_len: int, seed: int) -> dict:
    """Measure ITL stall inflicted on `num_bg` decoding requests when a 3,072-token prompt arrives at 1 s."""
    rng = random.Random(seed)
    background = random_requests(rng, num_bg, input_len, output_len)
    long_req = random_requests(rng, 1, LONG_PROMPT, 16, start_id=10_000)[0]
    warm_up(engine, input_len, seed)
    records, _ = drive(engine, timed(background + [long_req], [0.0] * len(background) + [LONG_ARRIVAL_S]))
    gaps = [gap for r in records if r.req_id != long_req.req_id
            for t, gap in zip(r.token_times[1:], r.itls) if t >= LONG_ARRIVAL_S]
    long_rec = next(r for r in records if r.req_id == long_req.req_id)
    summary = {
        "background_itl_ms": distribution_ms(gaps),
        "max_gap_ms": max(gaps) * 1000,
        "long_ttft_ms": long_rec.ttft * 1000,
    }
    return {"summary": summary}


def make_engine_for(kind: str, model, model_dir: Path, config: EngineConfig):
    """Instantiate paged Engine, NaiveEngine, or ContiguousKVEngine around `model`."""
    if kind == "naive":
        return build_naive_engine(model, model_dir, config)
    if kind == "contiguous":
        return build_contiguous_engine(model, model_dir, config)
    return build_engine(model, model_dir, config)


def main() -> None:
    """CLI entrypoint for running one benchmark against one engine configuration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bench", choices=list(DEFAULTS))
    parser.add_argument("--engine", default="paged", choices=["paged", "naive", "contiguous"])
    parser.add_argument("--out", type=Path, default=Path("results/run"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rate", type=float)
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--input-len", type=int)
    parser.add_argument("--output-len", type=int)
    parser.add_argument("--prefix-len", type=int, default=384)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    rate, n_prompts, in_len, out_len = DEFAULTS[args.bench]
    rate = args.rate if args.rate is not None else rate
    n_prompts = args.num_prompts if args.num_prompts is not None else n_prompts
    in_len = args.input_len if args.input_len is not None else in_len
    out_len = args.output_len if args.output_len is not None else out_len

    cfg = config_from(args.set)
    model_dir = find_model_dir(cfg.model_id)
    model = load_model(model_dir, cfg.dtype)
    cal = calibrate()
    summaries, desc = [], {}
    for seed in args.seeds:
        eng = make_engine_for(args.engine, model, model_dir, cfg)
        desc = eng.describe()
        if args.bench == "latency":
            res = run_latency(eng, n_prompts, in_len, out_len, args.runs, seed)
        elif args.bench == "stall":
            res = run_stall(eng, n_prompts, in_len, out_len, seed)
        else:
            res = run_online(eng, args.bench, rate, n_prompts, in_len, out_len, seed, args.prefix_len)
        save_json(args.out / f"{args.bench}-seed{seed}.json", res)
        summaries.append(res["summary"])
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    median = median_over_seeds(summaries)
    save_json(args.out / f"{args.bench}-summary.json", median)
    save_json(args.out / f"{args.bench}-env.json", capture_env(cfg, command=" ".join(sys.argv),
                                                                engine=desc, calibration=cal))
    print(median)


if __name__ == "__main__":
    main()
