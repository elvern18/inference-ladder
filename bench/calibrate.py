"""Quick 1-second GPU sanity calibration: kernel launch overhead, copy GB/s, and BF16 GEMM TFLOPS."""

import statistics
import time

import torch

from bench.bandwidth import copy_bandwidth


def launch_us(n_ops: int = 2000, trials: int = 5) -> float:
    """Median CPU dispatch microseconds per tiny GPU kernel launch."""
    x = torch.zeros(1, device="cuda")
    for _ in range(200):
        x.add_(1)
    torch.cuda.synchronize()
    results = []
    for _ in range(trials):
        start = time.perf_counter()
        for _ in range(n_ops):
            x.add_(1)
        torch.cuda.synchronize()
        results.append((time.perf_counter() - start) / n_ops * 1e6)
    return statistics.median(results)


def matmul_tflops(m: int = 4096, k: int = 1024, n: int = 3072, repeats: int = 20) -> float:
    """Achieved BF16 GEMM TFLOPS on Qwen3's MLP shape ([m, 1024] x [1024, 3072])."""
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    a @ b  # warmup
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        a @ b
    end.record()
    end.synchronize()
    return 2 * m * k * n * repeats / (start.elapsed_time(end) / 1000) / 1e12


def calibrate() -> dict:
    """Run all three machine-speed probes (~1 second total)."""
    return {
        "launch_us": launch_us(),
        "copy_gbps": copy_bandwidth(1 << 28, 10),
        "matmul_tflops": matmul_tflops(),
    }


if __name__ == "__main__":
    print(calibrate())
