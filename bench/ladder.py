"""Unified one-command ladder ablation runner: runs all 11 cumulative steps -> SUMMARY.md.

    HF_HUB_OFFLINE=1 .venv/bin/python -m bench.ladder --quick --include-http
    HF_HUB_OFFLINE=1 .venv/bin/python -m bench.ladder --full --include-http
    HF_HUB_OFFLINE=1 .venv/bin/python -m bench.ladder --steps paged-static continuous triton-paged --seeds 0
"""

import argparse
import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from bench.bandwidth import measure_bandwidth
from bench.baselines.contiguous_kv import build_contiguous_engine
from bench.baselines.naive import build_naive_engine
from bench.calibrate import calibrate
from bench.env import capture_env, save_json
from bench.metrics import median_over_seeds
from bench.race import run_race
from bench.run import run_latency, run_online, run_stall
from inference_ladder.config import EngineConfig
from inference_ladder.engine import Engine, build_engine
from inference_ladder.model.config import find_model_dir, load_eos_ids
from inference_ladder.model.loader import load_model
from inference_ladder.runner import ModelRunner


@dataclass(frozen=True)
class StepSpec:
    """One step on the cumulative ablation ladder."""

    num: int
    name: str
    kind: str  # "bandwidth" | "naive" | "contiguous" | "paged" | "http"
    delta: str
    workloads: tuple[str, ...]
    overrides: dict
    ref_target: str


LADDER: tuple[StepSpec, ...] = (
    StepSpec(0, "bandwidth", "bandwidth", "1 GiB GPU copy BW + decode floor", ("bandwidth",), {},
             "~449-504 GB/s · floor ~2.4-2.7 ms/tok"),
    StepSpec(1, "naive", "naive", "NaiveEngine (no KV, static batch=8)", ("throughput", "latency"),
             {"max_batch_size": 8, "attn_backend": "gather", "cuda_graphs": False, "overlap": False, "compile": False},
             "~30 tok/s · ~31.6 ms/step"),
    StepSpec(2, "contiguous-kv", "contiguous", "ContiguousKVEngine (fixed 4096-tok slots, 6.5 GiB)",
             ("serve", "throughput"),
             {"kv_memory_gib": 6.5, "attn_backend": "gather", "cuda_graphs": False, "overlap": False, "compile": False},
             "~14 slots · serve TTFT ~2500 ms · TPOT ~27 ms · ~478 tok/s"),
    StepSpec(3, "paged-static", "paged", "static_batch=True, token_budget=1M, gather", ("serve", "throughput"),
             {"static_batch": True, "token_budget": 1_000_000, "attn_backend": "gather",
              "prefix_caching": False, "cuda_graphs": False, "overlap": False, "compile": False},
             "fits >14 concurrent reqs (~60K KV tokens)"),
    StepSpec(4, "continuous", "paged", "static_batch=False", ("serve", "throughput"),
             {"static_batch": False, "token_budget": 1_000_000, "attn_backend": "gather",
              "prefix_caching": False, "cuda_graphs": False, "overlap": False, "compile": False},
             "serve TTFT drops sharply (seconds -> ~70-100 ms)"),
    StepSpec(5, "chunked-prefill", "paged", "token_budget=512", ("serve", "throughput", "stall"),
             {"static_batch": False, "token_budget": 512, "attn_backend": "gather",
              "prefix_caching": False, "cuda_graphs": False, "overlap": False, "compile": False},
             "stall max gap shrinks sharply on 3,072-tok arrival"),
    StepSpec(6, "triton-paged", "paged", "attn_backend='triton'", ("serve", "throughput"),
             {"static_batch": False, "token_budget": 512, "attn_backend": "triton",
              "prefix_caching": False, "cuda_graphs": False, "overlap": False, "compile": False},
             "throughput jumps (~750 -> ~1,350 tok/s)"),
    StepSpec(7, "prefix-cache", "paged", "prefix_caching=True", ("serve", "throughput", "prefix"),
             {"static_batch": False, "token_budget": 512, "attn_backend": "triton",
              "prefix_caching": True, "cuda_graphs": False, "overlap": False, "compile": False},
             "prefix warm TTFT drops sharply"),
    StepSpec(8, "cuda-graphs", "paged", "cuda_graphs=True", ("serve", "throughput"),
             {"static_batch": False, "token_budget": 512, "attn_backend": "triton",
              "prefix_caching": True, "cuda_graphs": True, "overlap": False, "compile": False},
             "serve TPOT ~26 -> ~7.4 ms (~3.5x faster decode)"),
    StepSpec(9, "overlap", "paged", "overlap=True", ("serve", "throughput"),
             {"static_batch": False, "token_budget": 512, "attn_backend": "triton",
              "prefix_caching": True, "cuda_graphs": True, "overlap": True, "compile": False},
             "serve TPOT ~7.4 -> ~6.4 ms · ~1,533 tok/s"),
    StepSpec(10, "compile", "paged", "compile=True (all ON = default EngineConfig())", ("serve", "throughput"),
             {"static_batch": False, "token_budget": 512, "attn_backend": "triton",
              "prefix_caching": True, "cuda_graphs": True, "overlap": True, "compile": True},
             "serve TPOT ~6.4 -> ~4.7 ms · ~1,828 tok/s"),
    StepSpec(11, "http-race", "http", "server.py vs vLLM 0.34.0 (vllm bench serve)", ("http",), {},
             "~85% of vLLM tok/s; c=1 TPOT within ~10%"),
)

COUNTS_QUICK = {"serve": 80, "throughput": 80, "prefix": 80, "naive_throughput": 16, "latency_runs": 5}
COUNTS_FULL = {"serve": 400, "throughput": 400, "prefix": 400, "naive_throughput": 32, "latency_runs": 20}


def step_config(spec: StepSpec, n_pages: int | None, kv_gib: float) -> EngineConfig:
    """Build EngineConfig for a ladder step with optional pool override."""
    overrides = dict(spec.overrides)
    if "kv_memory_gib" not in overrides:
        overrides["kv_memory_gib"] = kv_gib
    if n_pages is not None and spec.kind == "paged":
        overrides["n_pages"] = n_pages
    return EngineConfig(**overrides)


def build_for_step(spec: StepSpec, model, model_dir: Path, cfg: EngineConfig):
    """Instantiate the baseline or paged engine required by `spec`."""
    if spec.kind == "naive":
        return build_naive_engine(model, model_dir, cfg)
    if spec.kind == "contiguous":
        return build_contiguous_engine(model, model_dir, cfg)
    return build_engine(model, model_dir, cfg)


def run_step_workloads(spec: StepSpec, model, model_dir: Path, seeds: list[int],
                       counts: dict, out_dir: Path, n_pages: int | None, kv_gib: float) -> dict:
    """Run all workloads for one engine step across `seeds`, with a fresh cold BlockManager per run.

    Key point: for paged steps we construct ModelRunner (and capture CUDA graphs) once per step,
    then wrap a fresh Engine around it for every (workload, seed) so PrefixCache never leaks
    cached prompts from `serve` into `throughput`.
    """
    cfg = step_config(spec, n_pages, kv_gib)
    eos_ids = load_eos_ids(model_dir)
    runner = ModelRunner(model, cfg) if spec.kind == "paged" else None
    per_bench: dict[str, list[dict]] = {w: [] for w in spec.workloads}
    desc = {}
    try:
        for w in spec.workloads:
            for seed in seeds:
                eng = (Engine(runner, cfg, eos_ids) if runner is not None
                       else build_for_step(spec, model, model_dir, cfg))
                desc = eng.describe()
                res = _run_one_workload(eng, spec.kind, w, counts, seed)
                save_json(out_dir / f"{w}-seed{seed}.json", res)
                per_bench[w].append(res["summary"])
                del eng
                if runner is None:
                    gc.collect()
                    torch.cuda.empty_cache()
    finally:
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    medians = {w: median_over_seeds(vals) for w, vals in per_bench.items()}
    save_json(out_dir / "summary.json", {"step": spec.name, "engine": desc, "workloads": medians})
    return {"step": spec.name, "engine": desc, "workloads": medians}


def _run_one_workload(eng, kind: str, workload: str, counts: dict, seed: int) -> dict:
    """Dispatch one workload name to bench.run helpers."""
    if workload == "latency":
        return run_latency(eng, 8, 128, 64, counts["latency_runs"], seed)
    if workload == "stall":
        return run_stall(eng, 8, 128, 256, seed)
    if workload == "prefix":
        return run_online(eng, "prefix", 8.0, counts["prefix"], 128, 128, seed, prefix_len=384)
    if workload == "throughput":
        n = counts["naive_throughput"] if kind == "naive" else counts["throughput"]
        return run_online(eng, "throughput", float("inf"), n, 1024, 128, seed)
    return run_online(eng, "serve", 1.8, counts["serve"], 1024, 128, seed)


def format_summary(results: dict, env_info: dict, seeds: list[int], quick: bool) -> str:
    """Render `results/ladder/SUMMARY.md` from collected step summaries."""
    mode = "quick (1-seed sanity)" if quick else f"full ({len(seeds)}-seed median)"
    cal = env_info.get("calibration", {})
    lines = [
        "# inference-ladder · Unified Ablation Ladder Summary",
        "",
        f"- **Mode:** {mode} (`seeds={seeds}`)",
        f"- **GPU:** {env_info.get('gpu', '?')} · driver `{env_info.get('driver', '?')}` · "
        f"PyTorch `{env_info.get('torch', '?')}` · Triton `{env_info.get('triton', '?')}`",
        f"- **Calibration:** launch `{cal.get('launch_us', 0):.1f} µs` · "
        f"copy `{cal.get('copy_gbps', 0):.1f} GB/s` · BF16 GEMM `{cal.get('matmul_tflops', 0):.1f} TFLOPS`",
        "",
    ]
    if "bandwidth" in results:
        bw = results["bandwidth"]
        lines += [
            f"- **Step 0 Bandwidth:** `{bw['median_gbps']:.1f} GB/s` · decode step "
            f"`{bw['decode_step_bytes']:,} B` · hardware floor **`{bw['floor_ms_per_step']:.2f} ms/tok`** "
            f"(`{bw['floor_ms_at_spec_504']:.2f} ms/tok` at 504 GB/s spec)",
            "",
        ]
    lines += [
        "## Cumulative Ablation Ladder (in-process)",
        "",
        "| # | Step | Delta from previous | serve TTFT p50 / p99 (ms) | serve TPOT p50 / p99 (ms) "
        "| throughput (tok/s) | peak conc | KV pool (tok) | Reference sanity target |",
        "| ---: | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for spec in LADDER:
        if spec.kind in ("bandwidth", "http") or spec.name not in results:
            continue
        lines.append(_format_ladder_row(spec, results[spec.name]))
    lines += _format_extra_tables(results)
    return "\n".join(lines) + "\n"


def _format_ladder_row(spec: StepSpec, data: dict) -> str:
    """Format one markdown table row for an in-process engine ladder step."""
    w = data["workloads"]
    serve, thru = w.get("serve"), w.get("throughput")
    ttft = f"{serve['ttft_ms']['p50']:.1f} / {serve['ttft_ms']['p99']:.1f}" if serve else "–"
    tpot = f"{serve['tpot_ms']['p50']:.2f} / {serve['tpot_ms']['p99']:.2f}" if serve else "–"
    tps = f"{thru['output_tok_per_s']:.1f}" if thru else "–"
    peak = str(thru["peak_decoding"]) if thru else "–"
    kv_tok = f"{data['engine'].get('kv', {}).get('tokens', 0):,}" if "kv" in data["engine"] else "–"
    return (f"| {spec.num} | `{spec.name}` | {spec.delta} | {ttft} | {tpot} | "
            f"{tps} | {peak} | {kv_tok} | {spec.ref_target} |")


def _format_extra_tables(results: dict) -> list[str]:
    """Append dedicated sections for naive latency, chunked-prefill stall, prefix cache, and HTTP race."""
    lines: list[str] = []
    if "naive" in results and "latency" in results["naive"]["workloads"]:
        lat = results["naive"]["workloads"]["latency"]
        lines += ["", "## Step 1 · Naive latency (batch=8, 128 in / 64 out)", "",
                  f"- prefill p50: `{lat['prefill_ms']['p50']:.1f} ms` · "
                  f"decode step p50: `{lat['decode_step_ms']['p50']:.1f} ms` · "
                  f"full batch p50: `{lat['batch_ms']['p50']:.1f} ms`"]
    if "chunked-prefill" in results and "stall" in results["chunked-prefill"]["workloads"]:
        st = results["chunked-prefill"]["workloads"]["stall"]
        lines += ["", "## Step 5 · Chunked prefill stall isolation (3,072-tok arrival at 1 s)", "",
                  f"- background ITL p50 / p99: `{st['background_itl_ms']['p50']:.1f} / "
                  f"{st['background_itl_ms']['p99']:.1f} ms` · max gap: **`{st['max_gap_ms']:.1f} ms`** · "
                  f"long prompt TTFT: `{st['long_ttft_ms']:.1f} ms`"]
    if "prefix-cache" in results and "prefix" in results["prefix-cache"]["workloads"]:
        pr = results["prefix-cache"]["workloads"]["prefix"]
        lines += ["", "## Step 7 · Prefix cache workload (384 shared + 128 own, 8 req/s)", "",
                  f"- TTFT p50 / p99: **`{pr['ttft_ms']['p50']:.1f} / {pr['ttft_ms']['p99']:.1f} ms`** · "
                  f"TPOT p50: `{pr['tpot_ms']['p50']:.1f} ms` · output: `{pr['output_tok_per_s']:.1f} tok/s`"]
    if "http-race" in results and results["http-race"]:
        lines += _format_http_table(results["http-race"])
    return lines


def _format_http_table(race: dict) -> list[str]:
    """Render Step 11 HTTP race vs vLLM table."""
    lines = ["", "## Step 11 · HTTP Race vs vLLM 0.34.0 (`vllm bench serve`)", "",
             "| Load | Server | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) | ITL p99 (ms) | Output tok/s |",
             "| --- | --- | --- | --- | ---: | ---: |"]
    loads = list(next(iter(race.values())).keys()) if race else []
    for load in loads:
        for srv in ("inference-ladder", "vllm"):
            m = race.get(srv, {}).get(load)
            if not m:
                continue
            lines.append(f"| `{load}` | `{srv}` | {m['p50_ttft_ms']:.1f} / {m['p99_ttft_ms']:.1f} | "
                         f"{m['p50_tpot_ms']:.2f} / {m['p99_tpot_ms']:.2f} | "
                         f"{m['p99_itl_ms']:.1f} | {m['output_throughput']:.1f} |")
    return lines


def select_steps(requested: list[str] | None, include_http: bool) -> list[StepSpec]:
    """Filter LADDER steps by `--steps` or default (0..10 plus 11 when `--include-http`)."""
    if requested:
        by_name = {s.name: s for s in LADDER}
        unknown = [n for n in requested if n not in by_name]
        if unknown:
            raise ValueError(f"unknown steps {unknown}; choices: {list(by_name)}")
        return [by_name[n] for n in requested]
    return [s for s in LADDER if s.kind != "http" or include_http]


def main() -> None:
    """Run the selected ladder steps and write raw JSONs + `SUMMARY.md`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="1-seed quick sanity sweep (~15-20 min)")
    parser.add_argument("--full", action="store_true", help="3-seed 400-prompt publishable sweep (default)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--steps", nargs="+", default=None, help="Subset of ladder step names to run")
    parser.add_argument("--include-http", action="store_true", help="Include Step 11 HTTP race vs vLLM")
    parser.add_argument("--n-pages", type=int, default=None, help="Pin paged KV pool size across steps")
    parser.add_argument("--kv-memory-gib", type=float, default=6.5)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM util in Step 11")
    parser.add_argument("--out", type=Path, default=Path("results/ladder"))
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else ([0] if args.quick else [0, 1, 2])
    counts = COUNTS_QUICK if args.quick else COUNTS_FULL
    steps = select_steps(args.steps, args.include_http)

    cal = calibrate()
    env_info = capture_env(command=" ".join(sys.argv), calibration=cal, seeds=seeds, quick=args.quick)
    save_json(args.out / "env.json", env_info)

    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    need_model = any(s.kind in ("naive", "contiguous", "paged") for s in steps)
    model_dir = find_model_dir()
    model = load_model(model_dir, torch.bfloat16) if need_model else None

    for spec in steps:
        print(f"\n=== Step {spec.num}: {spec.name} ({spec.delta}) ===", flush=True)
        if spec.kind == "bandwidth":
            bw = measure_bandwidth()
            save_json(args.out / "bandwidth" / "bandwidth.json", bw)
            results["bandwidth"] = bw
            print(f"  bandwidth={bw['median_gbps']:.1f} GB/s  floor={bw['floor_ms_per_step']:.2f} ms/tok", flush=True)
        elif spec.kind == "http":
            if model is not None:
                del model
                model = None
                gc.collect()
                torch.cuda.empty_cache()
            race = run_race(args.out / "http-race", ["inference-ladder", "vllm"], seeds, quick=args.quick,
                            n_pages=args.n_pages, gpu_util=args.gpu_memory_utilization)
            results["http-race"] = race
        else:
            res = run_step_workloads(spec, model, model_dir, seeds, counts, args.out / spec.name,
                                     args.n_pages, args.kv_memory_gib)
            results[spec.name] = res
        save_json(results_path, results)
        (args.out / "SUMMARY.md").write_text(format_summary(results, env_info, seeds, args.quick))

    print(f"\nDone! Summary written to {args.out / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
