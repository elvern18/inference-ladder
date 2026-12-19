"""Baseline 2: ContiguousKVEngine (fixed-slot contiguous KV cache, static batching).

Self-contained baseline: keeps contiguous-slot KV storage and attention completely outside
`inference_ladder/` while driving the exact same `Qwen3ForCausalLM` weights and `project_qkv()`.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from bench.baselines.naive import pad_rows
from inference_ladder.config import EngineConfig
from inference_ladder.model.attention import causal_attention
from inference_ladder.model.config import ModelConfig, find_model_dir, load_eos_ids
from inference_ladder.model.loader import load_model
from inference_ladder.model.qwen3 import Qwen3ForCausalLM
from inference_ladder.request import Request, Sequence, TokenEvent
from inference_ladder.sampler import sample


class ContiguousKVCache:
    """Pre-allocated `[L, n_slots, max_len, 8, 128]` K/V pool reserving max_len per request.

    Key point: at max_len=4096 in BF16, one Qwen3-0.6B slot costs 448 MiB, so 6.5 GiB
    fits only 14 concurrent requests regardless of their actual prompt/output lengths.
    """

    def __init__(self, cfg: ModelConfig, n_slots: int, max_len: int, dtype: torch.dtype, device: torch.device):
        shape = (cfg.num_hidden_layers, n_slots, max_len, cfg.num_key_value_heads, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.n_slots, self.max_len = n_slots, max_len

    def write(self, layer: int, sb: "SlotBatch", k: Tensor, v: Tensor) -> None:
        """Write only real (non-padding) tokens from `[B, T, 8, 128]` into `[layer, slot, pos]`."""
        rk = k.flatten(0, 1).index_select(0, sb.real_index)
        rv = v.flatten(0, 1).index_select(0, sb.real_index)
        self.k[layer, sb.write_slot, sb.write_pos] = rk
        self.v[layer, sb.write_slot, sb.write_pos] = rv

    def read(self, layer: int, sb: "SlotBatch") -> tuple[Tensor, Tensor]:
        """Gather `[B, context_len, 8, 128]` K and V slices for active slots."""
        return self.k[layer, sb.slots, :sb.context_len], self.v[layer, sb.slots, :sb.context_len]

    def describe(self) -> dict:
        per_slot = 2 * self.k[:, 0].numel() * self.k.element_size()
        return {"layout": "contiguous_slots", "n_slots": self.n_slots, "max_len": self.max_len,
                "tokens": self.n_slots * self.max_len, "slot_mib": per_slot / 2**20,
                "total_gib": self.n_slots * per_slot / 2**30}


@dataclass
class SlotBatch:
    """Per-step indexing metadata mapping a right-padded `[B, T]` batch to fixed KV slots."""

    cache: ContiguousKVCache
    slots: Tensor  # [B] int64
    positions: Tensor  # [B, T] int64
    real_index: Tensor  # [n_real] int64
    write_slot: Tensor  # [n_real] int64
    write_pos: Tensor  # [n_real] int64
    context_len: int
    mask: Tensor  # [B, 1, T, context_len] bool
    from_zero: bool


def build_slot_batch(cache: ContiguousKVCache, slots: list[int], starts: list[int],
                     n_new: list[int], device: torch.device) -> SlotBatch:
    """Build SlotBatch tensors and causal attention mask for one static-batch step."""
    offsets = torch.arange(max(n_new))
    positions = torch.tensor(starts)[:, None] + offsets  # [B, T]
    real = offsets < torch.tensor(n_new)[:, None]  # [B, T]
    slot_ids = torch.tensor(slots, dtype=torch.long)
    context_len = max(s + n for s, n in zip(starts, n_new))
    pos_dev = positions.to(device)
    keys = torch.arange(context_len, device=device)
    mask = (keys[None, None, :] <= pos_dev[:, :, None])[:, None]  # [B, 1, T, context_len]
    return SlotBatch(
        cache=cache, slots=slot_ids.to(device), positions=pos_dev,
        real_index=real.flatten().nonzero().squeeze(1).to(device),
        write_slot=slot_ids[:, None].expand_as(real)[real].to(device),
        write_pos=positions[real].to(device), context_len=context_len,
        mask=mask, from_zero=not any(starts),
    )


def slot_bytes(cfg: ModelConfig, max_len: int, dtype: torch.dtype) -> int:
    """Bytes of one max_len slot across all layers (448 MiB at max_len=4096 BF16)."""
    itemsize = torch.empty(0, dtype=dtype).element_size()
    return 2 * cfg.num_hidden_layers * max_len * cfg.num_key_value_heads * cfg.head_dim * itemsize


def slots_that_fit(cfg: ModelConfig, max_len: int, dtype: torch.dtype, budget_gib: float,
                   free_fraction: float, device: torch.device) -> int:
    """Compute how many fixed slots fit under `min(budget_gib, free_fraction * free_vram)`."""
    free_bytes, _ = torch.cuda.mem_get_info(device)
    budget = min(budget_gib * 2**30, free_bytes * free_fraction)
    return int(budget // slot_bytes(cfg, max_len, dtype))


def contiguous_attn(attn, layer: int, x: Tensor, sb: SlotBatch) -> Tensor:
    """Run one layer's attention using `attn.project_qkv` and contiguous slot KV storage."""
    q, k, v = attn.project_qkv(x, sb.positions)
    sb.cache.write(layer, sb, k, v)
    if sb.from_zero:
        out = causal_attention(q, k, v)
    else:
        ck, cv = sb.cache.read(layer, sb)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), ck.transpose(1, 2), cv.transpose(1, 2),
            attn_mask=sb.mask, enable_gqa=True,
        ).transpose(1, 2)
    return attn.o_proj(out.flatten(-2))


@torch.inference_mode()
def forward_contiguous(model: Qwen3ForCausalLM, input_ids: Tensor, sb: SlotBatch) -> Tensor:
    """Run all 28 Qwen3 layers against a ContiguousKVCache without touching inference_ladder/model/."""
    h = model.model.embed_tokens(input_ids)
    residual = torch.zeros_like(h)
    for i, layer in enumerate(model.model.layers):
        h, residual = layer.input_layernorm(h, residual)
        h = contiguous_attn(layer.self_attn, i, h, sb)
        h, residual = layer.post_attention_layernorm(h, residual)
        h = layer.mlp(h)
    return model.model.norm(h, residual)[0]


class ContiguousKVEngine:
    """Static-batching engine with fixed max_len contiguous KV slots, matching Engine's API."""

    def __init__(self, model: Qwen3ForCausalLM, config: EngineConfig, eos_ids: tuple[int, ...],
                 n_slots: int | None = None):
        """Allocate fixed KV slots up front sized to `config.kv_memory_gib`."""
        self.model = model
        self.model.use_compiled(False)
        self.device = model.lm_head.weight.device
        self.config = config
        self.eos_ids = eos_ids
        slots = n_slots or slots_that_fit(
            model.cfg, config.max_len, config.dtype, config.kv_memory_gib,
            config.kv_memory_fraction, self.device,
        )
        self.cache = ContiguousKVCache(model.cfg, slots, config.max_len, config.dtype, self.device)
        info = self.cache.describe()
        print(f"KV cache: {slots} slots x {config.max_len} tokens, {info['slot_mib']:.0f} MiB each, "
              f"{info['total_gib']:.2f} GiB", flush=True)
        self.free_slots = list(range(slots))
        self.waiting: deque[Sequence] = deque()
        self.batch: list[Sequence] = []
        self.slot_of: dict[int | str, int] = {}

    def add_request(self, req: Request) -> None:
        """Validate total length <= max_len and queue the request."""
        if len(req.prompt_ids) + req.max_tokens > self.config.max_len:
            raise ValueError(f"request {req.req_id} exceeds max_len {self.config.max_len}")
        self.waiting.append(Sequence(req, self.eos_ids))

    def has_unfinished(self) -> bool:
        """True while any request is waiting or active."""
        return bool(self.waiting) or bool(self.batch)

    @torch.inference_mode()
    def _forward(self, active: list[Sequence]) -> Tensor:
        """Compute only new tokens for each active row against its contiguous KV slot."""
        new_tokens = [s.tokens[s.n_computed:] for s in active]
        n_new = [len(t) for t in new_tokens]
        slots = [self.slot_of[s.req.req_id] for s in active]
        sb = build_slot_batch(self.cache, slots, [s.n_computed for s in active], n_new, self.device)
        hidden = forward_contiguous(self.model, pad_rows(new_tokens, self.device), sb)
        last = hidden[torch.arange(len(active), device=self.device), torch.tensor(n_new, device=self.device) - 1]
        return self.model.compute_logits(last)

    def _start_batch(self) -> list[Sequence]:
        """Admit up to min(free_slots, max_batch_size) waiting requests into fixed slots."""
        limit = self.config.max_batch_size or len(self.free_slots)
        n = min(len(self.waiting), len(self.free_slots), limit)
        batch = [self.waiting.popleft() for _ in range(n)]
        for seq in batch:
            self.slot_of[seq.req.req_id] = self.free_slots.pop()
        return batch

    def step(self) -> list[TokenEvent]:
        """Run one static-batch cached step and free slots once the entire batch finishes."""
        if not self.batch:
            self.batch = self._start_batch()
        active = [seq for seq in self.batch if not seq.finished]
        if not active:
            return []
        tokens = sample(self._forward(active), active).tolist()
        events = []
        for seq, tok in zip(active, tokens):
            seq.n_computed = len(seq.tokens)
            seq.append(tok)
            events.append(TokenEvent(seq.req.req_id, tok, seq.finished))
        if all(seq.finished for seq in self.batch):
            self.free_slots.extend(self.slot_of.pop(seq.req.req_id) for seq in self.batch)
            self.batch = []
        return events

    def describe(self) -> dict:
        """Settings and slot-pool geometry recorded beside benchmark numbers."""
        return {"engine": "contiguous_kv", "scheduling": "static batch (fixed-slot KV)",
                "max_batch_size": self.config.max_batch_size, "kv": self.cache.describe()}


def build_contiguous_engine(model: Qwen3ForCausalLM, model_dir: Path, config: EngineConfig,
                            n_slots: int | None = None) -> ContiguousKVEngine:
    """Wrap an already-loaded model in a fresh ContiguousKVEngine."""
    return ContiguousKVEngine(model, config, load_eos_ids(model_dir), n_slots=n_slots)


def load_contiguous_engine(config: EngineConfig, n_slots: int | None = None) -> ContiguousKVEngine:
    """Load Qwen3 from local cache and wrap it in a ContiguousKVEngine."""
    model_dir = find_model_dir(config.model_id)
    return build_contiguous_engine(load_model(model_dir, config.dtype), model_dir, config, n_slots=n_slots)
