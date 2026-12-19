"""HTTP race against vLLM 0.34.0 using vLLM's own `vllm bench serve` client on both servers.

    HF_HUB_OFFLINE=1 .venv/bin/python -m bench.race --quick --seeds 0
    HF_HUB_OFFLINE=1 .venv/bin/python -m bench.race --smoke
    HF_HUB_OFFLINE=1 .venv/bin/python -m bench.race          # full 3-seed race
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from bench.env import capture_env, save_json
from inference_ladder.model.config import MODEL_ID

VLLM = Path.home() / "inference/.venv/bin/vllm"
PAGE_BYTES = 16 * 28 * 2 * 8 * 128 * 2  # 1,835,008 B (1.75 MiB per 16-token BF16 page)
LOADS_FULL = {
    "c1": ["--max-concurrency", "1", "--num-prompts", "48"],
    "c4": ["--max-concurrency", "4", "--num-prompts", "96"],
    "c16": ["--max-concurrency", "16", "--num-prompts", "192"],
    "rate1.8": ["--request-rate", "1.8", "--num-prompts", "400"],
    "rateinf": ["--request-rate", "inf", "--num-prompts", "400"],
}
LOADS_QUICK = {
    "c1": ["--max-concurrency", "1", "--num-prompts", "12"],
    "c4": ["--max-concurrency", "4", "--num-prompts", "24"],
    "c16": ["--max-concurrency", "16", "--num-prompts", "48"],
    "rate1.8": ["--request-rate", "1.8", "--num-prompts", "48"],
}
METRICS = ("p50_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p99_tpot_ms", "p50_itl_ms", "p99_itl_ms",
           "output_throughput", "request_throughput", "completed")


def start_server(name: str, port: int, log: Path, n_pages: int | None, gpu_util: float) -> subprocess.Popen:
    """Launch inference-ladder or vLLM server in a subprocess and wait until `/health` returns 200."""
    env = os.environ | {"HF_HUB_OFFLINE": "1"}
    if name == "inference-ladder":
        command = [sys.executable, "-m", "inference_ladder.server", "--port", str(port)]
        if n_pages is not None:
            command += ["--set", f"n_pages={n_pages}"]
    else:
        command = [str(VLLM), "serve", MODEL_ID, "--port", str(port), "--max-model-len", "4096",
                   "--gpu-memory-utilization", str(gpu_util), "--seed", "0"]
        if n_pages is not None:
            command += ["--kv-cache-memory-bytes", str(n_pages * PAGE_BYTES)]
    log.parent.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(command, stdout=log.open("w"), stderr=subprocess.STDOUT, env=env)
    wait_healthy(server, port, log)
    return server


def wait_healthy(server: subprocess.Popen, port: int, log: Path, timeout_s: float = 900) -> None:
    """Poll `/health` until 200; raise immediately if the subprocess exits."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            tail = log.read_text()[-1200:] if log.exists() else ""
            raise RuntimeError(f"server exited with {server.returncode}:\n{tail}")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise TimeoutError("server never became healthy")


def stop_server(server: subprocess.Popen) -> None:
    """Terminate server subprocess and pause briefly for CUDA memory release."""
    server.terminate()
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
    time.sleep(4)


def client_command(port: int, load: str, load_args: list[str], seed: int, out_dir: Path,
                   smoke: bool) -> list[str]:
    """Build exact `vllm bench serve` command for one load and seed."""
    lengths = ["128", "16"] if smoke else ["1024", "128"]
    return [
        str(VLLM), "bench", "serve", "--backend", "vllm", "--base-url", f"http://127.0.0.1:{port}",
        "--model", MODEL_ID, "--dataset-name", "random", "--random-input-len", lengths[0],
        "--random-output-len", lengths[1], "--random-range-ratio", "0", "--ignore-eos", "--temperature", "0",
        "--seed", str(seed), "--ready-check-timeout-sec", "600", "--num-warmups", "2",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99", "--disable-tqdm",
        "--save-result", "--result-dir", str(out_dir), "--result-filename", f"{load}-seed{seed}.json", *load_args,
    ]


def run_client(command: list[str], log: Path) -> dict:
    """Execute `vllm bench serve` and load the resulting JSON."""
    env = os.environ | {"HF_HUB_OFFLINE": "1"}
    with log.open("a") as out:
        subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
    result_dir = command[command.index("--result-dir") + 1]
    name = command[command.index("--result-filename") + 1]
    return json.loads((Path(result_dir) / name).read_text())


def parse_kv_line(log: Path, name: str) -> tuple[str, int | None]:
    """Extract printed KV cache line and (for inference-ladder) allocated page count."""
    text = log.read_text()
    pattern = r"KV cache: .*tokens" if name == "inference-ladder" else r"GPU KV cache size: .*tokens"
    found = re.findall(pattern, text)
    line = found[0] if found else "not found"
    pages = None
    if name == "inference-ladder":
        m = re.search(r"KV cache:\s*([\d,]+)\s*pages", text)
        pages = int(m.group(1).replace(",", "")) if m else None
    return line, pages


def short_line(result: dict) -> str:
    """Compact one-line progress digest for a client run."""
    keys = ("p50_ttft_ms", "p50_tpot_ms", "p99_itl_ms", "output_throughput")
    return " · ".join(f"{k} {result.get(k, float('nan')):.1f}" for k in keys)


def race_one(name: str, out: Path, loads: dict[str, list[str]], seeds: list[int],
             n_pages: int | None, gpu_util: float, smoke: bool) -> int | None:
    """Run all loads and seeds against one server; return inference-ladder's allocated n_pages if parsed."""
    port = 8100 if name == "inference-ladder" else 8200
    server_log = out / name / "server.log"
    server = start_server(name, port, server_log, n_pages, gpu_util)
    commands = []
    try:
        for load, load_args in loads.items():
            for seed in seeds:
                cmd = client_command(port, load, load_args, seed, out / name, smoke)
                commands.append(" ".join(cmd))
                res = run_client(cmd, out / name / "client.log")
                print(f"  {name:16s} {load:8s} seed={seed}  {short_line(res)}", flush=True)
    finally:
        stop_server(server)
    kv_line, parsed_pages = parse_kv_line(server_log, name)
    save_json(out / name / "env.json", {"commands": commands, "kv_pool": kv_line, "n_pages": parsed_pages})
    return parsed_pages


def summarize_race(out: Path, load_names: list[str]) -> dict:
    """Compute per-server, per-load median across all saved seed JSONs."""
    summary = {}
    for name in ("inference-ladder", "vllm"):
        for load in load_names:
            runs = [json.loads(f.read_text()) for f in sorted((out / name).glob(f"{load}-seed*.json"))]
            if runs:
                summary.setdefault(name, {})[load] = {m: statistics.median(r[m] for r in runs) for m in METRICS}
    return summary


def run_race(out: Path, servers: list[str], seeds: list[int], quick: bool = False,
             smoke: bool = False, n_pages: int | None = None, gpu_util: float = 0.85) -> dict:
    """Run the full or quick HTTP race and save race-summary.json + race-env.json."""
    loads = ({"smoke": ["--request-rate", "inf", "--num-prompts", "10"]} if smoke
             else (LOADS_QUICK if quick else LOADS_FULL))
    matched_pages = n_pages
    for name in (["inference-ladder"] if smoke else servers):
        parsed = race_one(name, out, loads, [0] if smoke else seeds, matched_pages, gpu_util, smoke)
        if name == "inference-ladder" and matched_pages is None and parsed is not None:
            matched_pages = parsed  # pin vLLM to the exact KV bytes inference-ladder allocated
    if smoke:
        return {}
    version = subprocess.run([str(VLLM), "--version"], capture_output=True, text=True).stdout.strip()
    sides = {f.parent.name: json.loads(f.read_text()) for f in out.glob("*/env.json")}
    save_json(out / "race-env.json", capture_env(None, vllm_client_version=version,
                                                 matched_n_pages=matched_pages, servers=sides))
    summary = summarize_race(out, list(loads))
    save_json(out / "race-summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="10 short prompts against inference-ladder only")
    parser.add_argument("--quick", action="store_true", help="Reduced prompt counts for fast sanity race")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=Path("results/ladder/http-race"))
    parser.add_argument("--n-pages", type=int, default=None, help="Override pool size on both servers")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--servers", nargs="+", default=["inference-ladder", "vllm"],
                        choices=["inference-ladder", "vllm"])
    args = parser.parse_args()
    summary = run_race(args.out, args.servers, args.seeds, quick=args.quick, smoke=args.smoke,
                       n_pages=args.n_pages, gpu_util=args.gpu_memory_utilization)
    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
