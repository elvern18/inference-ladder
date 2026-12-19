"""FlatBatch: pack every active request's new tokens end-to-end with zero padding."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .kv.cache import PagedKVCache
from .request import Sequence


@dataclass
class FlatBatch:
    """
    Packed step tensors shared across all 28 layers.

    FlatBatch removes extra zero padding in a batch of requests 

    work:       A (3-tok chunk)   B (1-tok decode)  C (1-tok decode)
    input_ids:  a0  a1  a2        b9                c4              [N=5], zero padding
    cu_seq_q:   0          3               4                 5      [B+1] request slices
    """

    cache: PagedKVCache
    attn_backend: str  # "triton" | "gather"
    input_ids: Tensor  # [N] int64
    positions: Tensor  # [N] int64: per-token position inside its own sequence
    cu_seq_q: Tensor  # [B+1] int32: cumulative query offsets
    max_q: int  # max query length (paged slice for triton, all requests for gather)
    slot_mapping: Tensor  # [N] int64: physical KV slot = page * page_size + offset
    block_tables: Tensor | None  # [B, max_pages] int32 (triton)
    context_lens: Tensor  # [B] int32: total keys (cached + new) per request
    last_rows: Tensor  # [B] int64: index of each request's last new token
    n_paged: int = 0  # leading requests routed through Triton paged kernel
    paged_rows: int = 0  # total rows owned by those n_paged requests
    cu_seq_fresh: Tensor | None = None  # [B - n_paged + 1] int32 for fresh prompts
    max_fresh: int = 0
    page_ids: Tensor | None = None  # [P] int64 concatenated page tables (gather)
    cu_seq_k: Tensor | None = None  # [B+1] int32 cumulative gathered KV offsets (gather)
    max_context: int = 0  # max context_len (gather)

def slot_of(block_table: list[int], position: int, page_size: int) -> int:
    """
    maps logical token `position` to physical flat slot `page * page_size + offset
    `"""
    logical_idx = position // page_size
    offset = position % page_size
    return block_table[logical_idx] * page_size + offset


def _pack_common(cache: PagedKVCache, work: list[tuple[Sequence, int]]) \
    -> tuple:
    """
    collect packed CPU lists of ids, positions, slots, context lengths, and cu_seq_q.
    """
    ids, positions, slots, context_lens, cu_q = [], [], [], [], [0]
    for seq, n_new in work:
        start, end = seq.n_computed, seq.n_computed + n_new
        ids += seq.tokens[start:end]
        positions += range(start, end)
        slots += [slot_of(seq.block_table, p, cache.page_size) for p in range(start, end)]
        context_lens.append(end)
        cu_q.append(cu_q[-1] + n_new)
    return ids, positions, slots, context_lens, cu_q


def _gather_meta(
    cache: PagedKVCache, 
    work: list[tuple[Sequence, int]], 
    context_lens: list[int],
    device
) -> dict:
    """
    build page_ids and cu_seq_k tensors required by attn_backend='gather'
    """
    page_ids, cu_k = [], [0]
    for (seq, _), end in zip(work, context_lens):
        n_pages = -(-end // cache.page_size)
        page_ids += seq.block_table[:n_pages]
        cu_k.append(cu_k[-1] + n_pages * cache.page_size)
    return {
        "max_q": max(n for _, n in work),
        "block_tables": None,
        "page_ids": torch.tensor(page_ids, dtype=torch.long).to(device, non_blocking=True),
        "cu_seq_k": torch.tensor(cu_k, dtype=torch.int32).to(device, non_blocking=True),
        "max_context": max(context_lens),
    }


def _triton_meta(cache: PagedKVCache, work: list[tuple[Sequence, int]], cu_q: list[int], device) -> dict:
    """Build block_tables and paged/fresh split required by attn_backend='triton'."""
    width = max(len(seq.block_table) for seq, _ in work)
    tables = [seq.block_table + [0] * (width - len(seq.block_table)) for seq, _ in work]
    flash_ok = cache.k.is_cuda and cache.k.dtype != torch.float32
    n_paged = sum(1 for seq, _ in work if seq.n_computed > 0 or not flash_ok)
    paged_rows = cu_q[n_paged]
    fresh = [n_new for _, n_new in work[n_paged:]]
    cu_fresh = [c - paged_rows for c in cu_q[n_paged:]]
    return {
        "max_q": max((n for _, n in work[:n_paged]), default=0),
        "block_tables": torch.tensor(tables, dtype=torch.int32).to(device, non_blocking=True),
        "n_paged": n_paged,
        "paged_rows": paged_rows,
        "cu_seq_fresh": torch.tensor(cu_fresh, dtype=torch.int32).to(device, non_blocking=True),
        "max_fresh": max(fresh, default=0),
    }


def build_batch(cache: PagedKVCache, work: list[tuple[Sequence, int]], device,
                attn_backend: str = "triton") -> FlatBatch:
    """Pack `(sequence, n_new)` work items into one FlatBatch on `device` (non-blocking copy)."""
    ids, positions, slots, context_lens, cu_q = _pack_common(cache, work)
    as_long = lambda xs: torch.tensor(xs, dtype=torch.long).to(device, non_blocking=True)  # noqa: E731
    as_int = lambda xs: torch.tensor(xs, dtype=torch.int32).to(device, non_blocking=True)  # noqa: E731
    extra = (_gather_meta(cache, work, context_lens, device) if attn_backend == "gather"
             else _triton_meta(cache, work, cu_q, device))
    return FlatBatch(
        cache=cache, attn_backend=attn_backend, input_ids=as_long(ids), positions=as_long(positions),
        cu_seq_q=as_int(cu_q), slot_mapping=as_long(slots), context_lens=as_int(context_lens),
        last_rows=as_long([end - 1 for end in cu_q[1:]]), **extra,
    )