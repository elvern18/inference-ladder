"""Measure GPU device-to-device copy bandwidth and derive the Qwen3-0.6B BF16 decode floor."""

import argparse
import statistics
import sys
from pathlib import Path

import torch

from bench.env import capture_env, save_json
from inference_ladder.model.config import find_model_dir, load_config


def copy_bandwidth(n_bytes: int, repeats: int) -> float:
    """Time `repeats` GPU copies of `n_bytes` and return achieved GB/s (counting read + write)."""
    src = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    dst.copy_(src)  # warmup
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        dst.copy_(src)
    end.record()
    end.synchronize()
    seconds = start.elapsed_time(end) / 1000
    return 2 * n_bytes * repeats / seconds / 1e9


def decode_step_bytes(model_dir: Path) -> int:
    """Weight bytes read in one BF16 decode step (28 layers + LM head once = 1,192,097,792 B)."""
    cfg = load_config(model_dir)
    attn = cfg.hidden_size * cfg.head_dim * (2 * cfg.num_attention_heads + 2 * cfg.num_key_value_heads)
    mlp = 3 * cfg.hidden_size * cfg.intermediate_size
    norms = 2 * cfg.hidden_size + 2 * cfg.head_dim
    layers = cfg.num_hidden_layers * (attn + mlp + norms)
    return 2 * (layers + cfg.vocab_size * cfg.hidden_size)


def measure_bandwidth(trials: int = 3, n_bytes: int = 1 << 30, repeats: int = 20) -> dict:
    """Run `trials` 1-GiB copy benchmarks and compute the hardware decode floor in ms/token."""
    readings = [copy_bandwidth(n_bytes, repeats) for _ in range(trials)]
    gbps = statistics.median(readings)
    step_bytes = decode_step_bytes(find_model_dir())
    return {
        "trials_gbps": readings,
        "median_gbps": gbps,
        "decode_step_bytes": step_bytes,
        "floor_ms_per_step": step_bytes / (gbps * 1e9) * 1000,
        "floor_ms_at_spec_504": step_bytes / 504e9 * 1000,
    }


def main() -> None:
    """CLI: measure 1 GiB copy bandwidth and write bandwidth.json + env.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/ladder/bandwidth"))
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    result = measure_bandwidth(args.trials)
    save_json(args.out / "bandwidth.json", result)
    save_json(args.out / "env.json", capture_env(command=" ".join(sys.argv)))
    print(result)


if __name__ == "__main__":
    main()
