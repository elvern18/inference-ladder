"""Baseline 1: NaiveEngine (no KV cache, static batching) reusing Qwen3ForCausalLM(batch=None)."""

from collections import deque
from pathlib import Path

import torch
from torch import Tensor

from inference_ladder.config import EngineConfig
from inference_ladder.model.config import find_model_dir, load_eos_ids
from inference_ladder.model.loader import load_model
from inference_ladder.model.qwen3 import Qwen3ForCausalLM
from inference_ladder.request import Request, Sequence, TokenEvent
from inference_ladder.sampler import sample

PAD_ID = 0


def pad_rows(rows: list[list[int]], device: torch.device) -> Tensor:
    """Right-pad variable-length token lists into one `[B, T]` int64 tensor on `device`."""
    out = torch.full((len(rows), max(len(r) for r in rows)), PAD_ID, dtype=torch.long)
    for i, row in enumerate(rows):
        out[i, :len(row)] = torch.tensor(row, dtype=torch.long)
    return out.to(device)


class NaiveEngine:
    """No-KV-cache static-batching engine exposing the exact same API as Engine.

    Key point: recomputes every sequence's full token history on every decode step
    (O(L^2) work per request) and blocks new arrivals until the entire active batch finishes.
    """

    def __init__(self, model: Qwen3ForCausalLM, config: EngineConfig, eos_ids: tuple[int, ...]):
        """Force eager ops (no compile) and initialize static-batch queues."""
        self.model = model
        self.model.use_compiled(False)
        self.device = model.lm_head.weight.device
        self.config = config
        self.eos_ids = eos_ids
        self.waiting: deque[Sequence] = deque()
        self.batch: list[Sequence] = []

    def add_request(self, req: Request) -> None:
        """Queue a request; it starts once the active batch empties."""
        if len(req.prompt_ids) + req.max_tokens > self.config.max_len:
            raise ValueError(f"request {req.req_id} exceeds max_len {self.config.max_len}")
        self.waiting.append(Sequence(req, self.eos_ids))

    def has_unfinished(self) -> bool:
        """True while any request is waiting or generating."""
        return bool(self.waiting) or bool(self.batch)

    @torch.inference_mode()
    def _forward(self, active: list[Sequence]) -> Tensor:
        """Recompute all tokens of every active sequence (`batch=None`) -> `[B, 151936]` logits."""
        lengths = torch.tensor([len(s.tokens) for s in active], device=self.device)
        input_ids = pad_rows([s.tokens for s in active], self.device)  # [B, T]
        hidden = self.model(input_ids)  # [B, T, 1024]
        last = hidden[torch.arange(len(active), device=self.device), lengths - 1]  # [B, 1024]
        return self.model.compute_logits(last)

    def step(self) -> list[TokenEvent]:
        """Run one static-batch full-recompute forward pass and emit one token per active row."""
        if not self.batch:
            n = min(self.config.max_batch_size, len(self.waiting))
            self.batch = [self.waiting.popleft() for _ in range(n)]
        active = [seq for seq in self.batch if not seq.finished]
        if not active:
            return []
        tokens = sample(self._forward(active), active).tolist()
        events = []
        for seq, tok in zip(active, tokens):
            seq.append(tok)
            events.append(TokenEvent(seq.req.req_id, tok, seq.finished))
        if all(seq.finished for seq in self.batch):
            self.batch = []
        return events

    def describe(self) -> dict:
        """Settings recorded beside baseline benchmark results."""
        return {"engine": "naive", "scheduling": "static batch (no KV cache)",
                "max_batch_size": self.config.max_batch_size}


def build_naive_engine(model: Qwen3ForCausalLM, model_dir: Path, config: EngineConfig) -> NaiveEngine:
    """Wrap an already-loaded model in a fresh NaiveEngine."""
    return NaiveEngine(model, config, load_eos_ids(model_dir))


def load_naive_engine(config: EngineConfig) -> NaiveEngine:
    """Load Qwen3 from local cache and wrap it in a NaiveEngine."""
    model_dir = find_model_dir(config.model_id)
    return build_naive_engine(load_model(model_dir, config.dtype), model_dir, config)
