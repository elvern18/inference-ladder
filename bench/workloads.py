"""Deterministic benchmark workloads: random prompts, shared-prefix prompts, and Poisson arrivals."""

import random
from dataclasses import dataclass

from inference_ladder.request import Request

N_REGULAR_IDS = 151_643  # exclude special tokens >= 151,643


@dataclass(frozen=True)
class TimedRequest:
    """A Request paired with its arrival offset in seconds from benchmark start."""

    arrival: float
    request: Request


def random_requests(rng: random.Random, n: int, input_len: int, output_len: int,
                    start_id: int = 0) -> list[Request]:
    """Generate `n` random-token requests with ignore_eos=True so every run does identical work."""
    return [
        Request(start_id + i, [rng.randrange(N_REGULAR_IDS) for _ in range(input_len)],
                output_len, ignore_eos=True)
        for i in range(n)
    ]


def shared_prefix_requests(rng: random.Random, n: int, prefix_len: int, input_len: int,
                           output_len: int) -> list[Request]:
    """Generate `n` requests sharing a common `prefix_len`-token prefix plus `input_len` unique tokens."""
    prefix = [rng.randrange(N_REGULAR_IDS) for _ in range(prefix_len)]
    own = random_requests(rng, n, input_len, output_len)
    return [Request(r.req_id, prefix + r.prompt_ids, output_len, ignore_eos=True) for r in own]


def poisson_arrivals(rng: random.Random, n: int, rate: float) -> list[float]:
    """Generate Poisson arrival timestamps at `rate` req/s (`rate=inf` sends all at t=0)."""
    if rate == float("inf"):
        return [0.0] * n
    times, now = [], 0.0
    for _ in range(n):
        now += rng.expovariate(rate)
        times.append(now)
    return times


def timed(requests: list[Request], arrivals: list[float]) -> list[TimedRequest]:
    """Zip requests with their arrival timestamps."""
    return [TimedRequest(t, r) for t, r in zip(arrivals, requests)]
