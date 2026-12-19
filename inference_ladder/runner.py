"""ModelRunner: owns the paged KV pool, packs FlatBatch, and returns next-token logits."""

import torch
from torch import Tensor

from .batch import FlatBatch, build_batch
from .config import EngineConfig
from .graphs import DecodeGraphRunner
from .kv.cache import PagedKVCache, pages_that_fit
from .model.qwen3 import Qwen3ForCausalLM
from .request import Sequence


def resolve_placeholders(input_ids: Tensor, future: Tensor) -> Tensor:
    """Replace negative placeholders `-(slot + 1)` with `future[slot]` in stream order on GPU."""
    # Example: -1 -> slot 0, -2 -> slot 1; clamp(min=0) keeps positive real token IDs in-bounds for future[]
    slots = (-input_ids - 1).clamp(min=0)
    return torch.where(input_ids < 0, future[slots], input_ids)
    
class ModelRunner:
    """Single GPU execution boundary: `(Sequence, n_new)` work in, `[B, 151936]` logits out.
    
    FYI: 
    Normal mode (training): 
    - builds an autograd tape (huge VRAM)  
    - tracks tensor version counters 
    - view metadata in C++ on every op.

    torch.no_grad(): 
    - drops the autograd tape
    - still tracks version counters 
    - still view metadata in C++ (just in case a tensor later touches a grad-enabled block).

    torch.inference_mode(): 
    - drops all three (autograd tape, version counters, view tracking) 
    - marks outputs as immutable inference tensors
    - the shortest C++ dispatch path in PyTorch and safe for CUDA graphs.
    """

    def __init__(self, model: Qwen3ForCausalLM, config: EngineConfig):
        """Allocate the paged KV pool (+ 1 spare dummy page) once up front and log its capacity."""
        self.model = model
        self.config = config
        self.device = model.lm_head.weight.device
        n_pages = config.n_pages or pages_that_fit(
            model.cfg, config.page_size, config.dtype, config.kv_memory_gib,
            config.kv_memory_fraction, self.device,
        )
        self.cache = PagedKVCache(model.cfg, n_pages + 1, config.page_size, config.dtype, self.device)
        self.n_pages = n_pages
        info = self.cache.describe()
        print(f"KV cache: {n_pages:,} pages x {config.page_size} tokens = {n_pages * config.page_size:,} tokens, "
              f"{n_pages * info['page_mib'] / 1024:.2f} GiB (+ 1 dummy page)", flush=True)

        self.future = torch.zeros(config.max_batch_size, dtype=torch.long, device=self.device)
        model.use_compiled(config.compile)  # switch ops BEFORE graph warmup/capture runs!
        self.graph_runner: DecodeGraphRunner | None = None

        if config.cuda_graphs:
            # Skip buckets bigger than max_batch_size (we'll never run that many seqs at once)
            buckets = tuple(b for b in config.graph_buckets if b <= config.max_batch_size)
            if not buckets:
                buckets = (config.max_batch_size,)
            max_pages = -(-config.max_len // config.page_size)  # ceil(max_len / page_size)
            self.graph_runner = DecodeGraphRunner(
                self.cache, n_pages, self._decode_logits, buckets, max_pages,
            )

    def remember(self, tokens: Tensor) -> list[int]:
        """Store sampled tokens [R] in GPU `future` buffer so step N+1 resolves placeholders on GPU."""
        # Runs in the same default CUDA stream, so step N+1 sees updated tokens with zero CPU sync
        self.future[:len(tokens)].copy_(tokens)
        return list(range(len(tokens)))

    def _decode_logits(self, batch: FlatBatch) -> Tensor:
        """
        graph-recorded forward body: resolve in-flight placeholders, run model, project logits.
        ie optimised version 
        
        1. swap any negative overlap placeholders `-1..-B` using `self.future` in GPU stream order.
        2. run all 28 Qwen3 layers on the static pre-sliced decode `batch` (no dynamic allocations).
        3. project EVERY row through `compute_logits(hidden)` 
            (decode has 1 tok/seq, so all rows are last).
        """
        # Runs INSIDE the CUDA graph so `-1..-B` placeholders resolve on GPU during 1-launch replay!
        input_ids = resolve_placeholders(batch.input_ids, self.future)
        hidden = self.model(input_ids, batch.positions, batch)
        # Every decode row IS a sequence's last token (1 tok/seq), so no hidden[last_rows] indexing needed
        return self.model.compute_logits(hidden)

    def _forward_eager(self, work: list[tuple[Sequence, int]]) -> Tensor:
        """
        Naive / fallback packed forward pass 
        (prefill, mixed steps, or `cuda_graphs=False`).

        1. pack variable-length tokens into a fresh `FlatBatch` on GPU 
        2. resolve any negative overlap placeholders (mixed steps can include active decode seqs).
        3. Run Qwen3 and project ONLY `hidden[batch.last_rows]`
             -> `[B, 151936]` fp32 logits.
        """
        batch = build_batch(self.cache, work, self.device, self.config.attn_backend)
        # Mixed steps can also include decoding seqs with negative `-1..-B` placeholders
        input_ids = resolve_placeholders(batch.input_ids, self.future)
        hidden = self.model(input_ids, batch.positions, batch)  # [N, 1024]
        return self.model.compute_logits(hidden[batch.last_rows])  # [B, 151936]

    @torch.inference_mode()
    def forward(self, work: list[tuple[Sequence, int]]) -> Tensor:
        """Dispatch decode-only steps to bucketed CUDA graphs (graphs.py), else run eager forward."""
        if self.graph_runner and self.graph_runner.can_replay(work):
            return self.graph_runner.replay(work)
        return self._forward_eager(work)

    def graph_stats(self) -> dict:
        """Return CUDA graph bucket metadata for Engine.describe() / env.json."""
        if self.graph_runner is not None:
            return self.graph_runner.stats()
        return {"enabled": False, "buckets": [], "capture_s": 0.0, "warmup_s": 0.0, "capture_mib": 0.0}