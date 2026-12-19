"""In-process benchmark drivers: open-loop Poisson `drive()` and closed-loop `drive_closed()`."""

import time
from collections import deque
from dataclasses import dataclass, field

from bench.workloads import TimedRequest


@dataclass
class RequestRecord:
    """Arrival time and per-token emission timestamps (in seconds from start) for one request."""

    req_id: int | str
    prompt_len: int
    arrival: float
    token_times: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        """Time to first token (includes queueing)."""
        return self.token_times[0] - self.arrival

    @property
    def e2e(self) -> float:
        """End-to-end latency from arrival to final token."""
        return self.token_times[-1] - self.arrival

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first; None if only 1 token emitted."""
        n = len(self.token_times)
        return (self.e2e - self.ttft) / (n - 1) if n > 1 else None

    @property
    def itls(self) -> list[float]:
        """Inter-token latencies between consecutive emitted tokens."""
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]


def drive(engine, requests: list[TimedRequest]) -> tuple[list[RequestRecord], float]:
    """Open-loop driver: submit requests at arrival times and step until every request completes."""
    pending = deque(sorted(requests, key=lambda r: r.arrival))
    records = {r.request.req_id: RequestRecord(r.request.req_id, len(r.request.prompt_ids), r.arrival)
               for r in requests}
    start = time.perf_counter()
    while pending or engine.has_unfinished():
        now = time.perf_counter() - start
        while pending and pending[0].arrival <= now:
            engine.add_request(pending.popleft().request)
        if engine.has_unfinished():
            events = engine.step()
            stamp = time.perf_counter() - start
            for ev in events:
                records[ev.req_id].token_times.append(stamp)
        elif pending:
            time.sleep(max(0.0, pending[0].arrival - (time.perf_counter() - start)))
    return list(records.values()), time.perf_counter() - start


def drive_closed(engine, requests: list, concurrency: int) -> tuple[list[RequestRecord], float]:
    """Closed-loop driver: keep `concurrency` requests active until all requests complete."""
    pending = deque(requests)
    records, live = {}, 0
    start = time.perf_counter()
    while pending or engine.has_unfinished():
        while pending and live < concurrency:
            req = pending.popleft()
            records[req.req_id] = RequestRecord(req.req_id, len(req.prompt_ids), time.perf_counter() - start)
            engine.add_request(req)
            live += 1
        events = engine.step()
        stamp = time.perf_counter() - start
        for ev in events:
            records[ev.req_id].token_times.append(stamp)
            live -= ev.finished
    return list(records.values()), time.perf_counter() - start
