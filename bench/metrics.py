"""Aggregate RequestRecords into latency percentiles (TTFT/TPOT/ITL/E2E), tok/s, and seed medians."""

import statistics
from collections import Counter

from bench.driver import RequestRecord

PERCENTILES = (50, 90, 99)


def percentile(values: list[float], p: float) -> float:
    """Linearly interpolated p-th percentile (matches NumPy default)."""
    xs = sorted(values)
    rank = (len(xs) - 1) * p / 100
    low = int(rank)
    high = min(low + 1, len(xs) - 1)
    return xs[low] + (xs[high] - xs[low]) * (rank - low)


def distribution_ms(values_s: list[float]) -> dict:
    """Compute p50, p90, p99, and mean in milliseconds from values in seconds."""
    ms = [v * 1000 for v in values_s]
    return {f"p{p}": percentile(ms, p) for p in PERCENTILES} | {"mean": statistics.fmean(ms)}


def peak_tokens_per_s(records: list[RequestRecord]) -> int:
    """Peak output tokens emitted within any single 1-second bucket."""
    per_second = Counter(int(t) for r in records for t in r.token_times)
    return max(per_second.values())


def peak_decoding(records: list[RequestRecord]) -> int:
    """Maximum number of requests concurrently between their first and last tokens."""
    edges = sorted(
        [(r.token_times[0], 1) for r in records] + [(r.token_times[-1], -1) for r in records],
        key=lambda e: (e[0], e[1]),
    )
    running = peak = 0
    for _, change in edges:
        running += change
        peak = max(peak, running)
    return peak


def summarize(records: list[RequestRecord], duration: float) -> dict:
    """Summarize throughput, peak concurrency, and TTFT/TPOT/ITL/E2E latency distributions."""
    n_in = sum(r.prompt_len for r in records)
    n_out = sum(len(r.token_times) for r in records)
    return {
        "completed": len(records),
        "duration_s": duration,
        "input_tokens": n_in,
        "output_tokens": n_out,
        "request_per_s": len(records) / duration,
        "output_tok_per_s": n_out / duration,
        "total_tok_per_s": (n_in + n_out) / duration,
        "peak_output_tok_per_s": peak_tokens_per_s(records),
        "peak_decoding": peak_decoding(records),
        "ttft_ms": distribution_ms([r.ttft for r in records]),
        "tpot_ms": distribution_ms([r.tpot for r in records if r.tpot is not None]),
        "itl_ms": distribution_ms([gap for r in records for gap in r.itls]),
        "e2e_ms": distribution_ms([r.e2e for r in records]),
    }


def median_over_seeds(summaries: list[dict]) -> dict:
    """Recursively take the median of every numeric leaf across per-seed summaries."""
    first = summaries[0]
    if isinstance(first, dict):
        return {key: median_over_seeds([s[key] for s in summaries]) for key in first}
    return statistics.median(summaries)
