"""
bucketed decode CUDA graphs: 
static GPU buffers, dummy-page padding, capture, and replay

naive inference: 
`_forward_eager` allocates fresh FlatBench tensors 
and launches Python->CUDA ops/step

optimised : 
DecodeGraphRunner freezes static GPU pointers,
pads to fixed buckets via dummy page #n_pages,
replays all 28 layers + Triton attention + lm_head in 1 host call

Toggle: EngineConfig.cuda_graphs: bool = False | True
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .batch import FlatBatch, slot_of
from .kv.cache import PagedKVCache
from .request import Sequence


@dataclass
class DecodeBuffers:
    """
    static GPU tensors whose exact memory addresses (pointers) 
    are frozen into captured CUDA graphs.


    1. Allocated ONCE at startup (`make_buffers`) sized to `max(buckets)`.
    2. Sliced into zero-copy views (`decode_batch`) so every bucket shares the same base GPU pointers.
    3. Overwritten in-place (`fill` / `fill_padding`) before each `graph.replay()`.
    """

    input_ids: Tensor  # [max_batch_size] int64
    positions: Tensor  # [max_batch_size] int64
    slot_mapping: Tensor  # [max_batch_size] int64
    block_tables: Tensor  # [max_batch_size, max_pages] int32
    context_lens: Tensor  # [max_batch_size] int32
    cu_seq_q: Tensor  # [max_batch_size + 1] int32: 0, 1, 2, ...
    last_rows: Tensor  # [max_batch_size] int64: 0, 1, 2, ...

def make_buffers(max_batch_size: int, max_pages: int, device) -> DecodeBuffers:
    """Allocate static DecodeBuffers once for the largest captured batch bucket."""
    zeros = lambda: torch.zeros(max_batch_size, dtype=torch.long, device=device)  
    return DecodeBuffers(
        input_ids=zeros(), positions=zeros(), slot_mapping=zeros(),
        block_tables=torch.zeros(max_batch_size, max_pages, dtype=torch.int32, device=device),
        # Default context_lens to 1 (never 0) so padded rows attend to 1 safe dummy slot
        context_lens=torch.ones(max_batch_size, dtype=torch.int32, device=device),
        cu_seq_q=torch.arange(max_batch_size + 1, dtype=torch.int32, device=device),
        last_rows=torch.arange(max_batch_size, dtype=torch.long, device=device),
    )


def decode_batch(cache: PagedKVCache, buf: DecodeBuffers, size: int) -> FlatBatch:
    """Zero-copy slice `buf.*[:size]` into a decode FlatBatch sharing the same GPU pointers."""
    return FlatBatch(
        cache=cache, attn_backend="triton", input_ids=buf.input_ids[:size], positions=buf.positions[:size],
        cu_seq_q=buf.cu_seq_q[:size + 1], max_q=1, slot_mapping=buf.slot_mapping[:size],
        block_tables=buf.block_tables[:size], context_lens=buf.context_lens[:size],
        last_rows=buf.last_rows[:size], n_paged=size, paged_rows=size,
        # Empty fresh slice [0] + max_fresh=0 skips the varlen_attn prefill branch
        cu_seq_fresh=buf.cu_seq_q[:1], max_fresh=0,
    )


def is_decode_only(work: list[tuple[Sequence, int]]) -> bool:
    """True when every scheduled request computes 1 new token atop an existing KV context."""
    return all(n_new == 1 and seq.n_computed > 0 for seq, n_new in work)


class DecodeGraphRunner:
    """Captures one decode CUDA graph per batch-size bucket and replays in place with dummy padding."""

    def __init__(self, cache: PagedKVCache, n_pages: int, run_decode: Callable[[FlatBatch], Tensor],
                 buckets: tuple[int, ...], max_pages: int):
        """Allocate static DecodeBuffers and capture all decode buckets (largest first)."""
        self.cache = cache
        self.n_pages = n_pages  # index of the extra reserved dummy trash page
        self.device = cache.k.device
        self.run_decode = run_decode  # callback: FlatBatch -> [size, vocab] logits
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, Tensor]] = {}
        self.capture_seconds = self.capture_mib = self.warmup_seconds = 0.0
        self.capture(buckets, max_pages)

    # ── Block A: In-Place Static Buffer Writers ───────────────────────────────

    def fill_padding(self, start: int, end: int) -> None:
        """Point padded graph rows [start..end) at the reserved dummy page `self.n_pages`."""
        if start >= end:
            return
        dummy = self.n_pages  # padded rows still execute every kernel; writing here protects live KV!
        self.buffers.input_ids[start:end] = 0
        self.buffers.positions[start:end] = 0
        self.buffers.slot_mapping[start:end] = dummy * self.cache.page_size
        self.buffers.block_tables[start:end] = dummy
        self.buffers.context_lens[start:end] = 1

    def fill(self, work: list[tuple[Sequence, int]]) -> None:
        """Copy active decode rows into static graph input buffers in-place (non-blocking H2D)."""
        page, width, b = self.cache.page_size, self.buffers.block_tables.shape[1], len(work)
        ids = [seq.tokens[seq.n_computed] for seq, _ in work]
        positions = [seq.n_computed for seq, _ in work]
        slots = [slot_of(seq.block_table, seq.n_computed, page) for seq, _ in work]
        # Right-pad each seq's block_table to fixed width `max_pages` so it fits [b, max_pages]
        tables = [seq.block_table + [0] * (width - len(seq.block_table)) for seq, _ in work]
        self.buffers.input_ids[:b].copy_(torch.tensor(ids), non_blocking=True)
        self.buffers.positions[:b].copy_(torch.tensor(positions), non_blocking=True)
        self.buffers.slot_mapping[:b].copy_(torch.tensor(slots), non_blocking=True)
        self.buffers.block_tables[:b].copy_(torch.tensor(tables, dtype=torch.int32), non_blocking=True)
        # context_len = position + 1 (includes the 1 new token being written this step)
        self.buffers.context_lens[:b].copy_(torch.tensor([p + 1 for p in positions], dtype=torch.int32),
                                            non_blocking=True)

    # ── Block B: Startup Capture ──────────────────────────────────────────────

    def _capture_one(self, size: int, pool) -> tuple[torch.cuda.CUDAGraph, Tensor]:
        """Warm up (compiling Inductor/Triton/cuBLAS) and record one bucket graph."""
        batch = decode_batch(self.cache, self.buffers, size)
        t0 = time.perf_counter()
        self.run_decode(batch)  # warmup: JIT compilation & workspace allocs are forbidden during capture
        torch.cuda.synchronize()
        self.warmup_seconds += time.perf_counter() - t0
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool):
            logits = self.run_decode(batch)  # output tensor lives at a fixed GPU address
        return graph, logits

    @torch.inference_mode()
    def capture(self, buckets: tuple[int, ...], max_pages: int) -> None:
        """Capture one decode graph per bucket (largest first, sharing one CUDA graph memory pool)."""
        start, mem_before = time.perf_counter(), torch.cuda.memory_reserved(self.device)
        self.buffers = make_buffers(max(buckets), max_pages, self.device)
        self.fill_padding(0, max(buckets))  # point all rows at dummy page before warmup/capture
        # Share 1 memory pool & capture largest bucket first so smaller buckets reuse its workspace RAM
        pool = torch.cuda.graph_pool_handle()
        for size in sorted(buckets, reverse=True):
            self.graphs[size] = self._capture_one(size, pool)
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - start
        self.capture_mib = (torch.cuda.memory_reserved(self.device) - mem_before) / 2**20
        print(f"CUDA graphs: {len(buckets)} decode buckets captured in {self.capture_seconds:.1f} s "
              f"({self.warmup_seconds:.1f} s warmup), {self.capture_mib:.0f} MiB", flush=True)

    # ── Block C: Live Replay & Stats ──────────────────────────────────────────

    def can_replay(self, work: list[tuple[Sequence, int]]) -> bool:
        """True when `work` is decode-only and fits inside the largest captured bucket."""
        return bool(self.graphs) and is_decode_only(work) and len(work) <= max(self.graphs)

    def replay(self, work: list[tuple[Sequence, int]]) -> Tensor:
        """Copy active decodes into static buffers, pad to next bucket, replay graph -> [B, 151936]."""
        size = min(s for s in self.graphs if s >= len(work))  # smallest captured bucket >= B
        self.fill(work)
        self.fill_padding(len(work), size)
        graph, logits = self.graphs[size]
        graph.replay()  # 1 host call replays all 28 layers + Triton attn + lm_head
        return logits[:len(work)]  # drop padded rows [len(work):size]

    def stats(self) -> dict:
        """Return captured bucket metadata for Engine.describe() / env.json."""
        return {
            "enabled": True,
            "buckets": sorted(self.graphs),
            "capture_s": self.capture_seconds,
            "warmup_s": self.warmup_seconds,
            "capture_mib": self.capture_mib,
        }
