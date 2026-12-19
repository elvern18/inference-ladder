"""Engine: unified add_request() / step() / has_unfinished() / abort() serving loop."""

from pathlib import Path
from dataclasses import dataclass 

import torch 
from torch import Tensor 

from .config import EngineConfig
from .kv.blocks import BlockManager
from .model.config import find_model_dir, load_eos_ids
from .model.loader import load_model
from .model.qwen3 import Qwen3ForCausalLM
from .request import Request, Sequence, TokenEvent
from .runner import ModelRunner
from .sampler import sample
from .scheduler import Scheduler


@dataclass
class InFlight:
    """Sampled tokens from one launched step traveling asynchronously back to pinned CPU memory."""

    seqs: list[Sequence]  # requests receiving a token from this step
    positions: list[int]  # placeholder index inside each seq.tokens
    tokens: Tensor  # [R] int64 in pinned host memory (valid once `done.synchronize()` completes)
    done: torch.cuda.Event | None  # GPU stream marker after D2H copy (None in CPU unit tests)


def start_copy(tokens: Tensor) -> tuple[Tensor, torch.cuda.Event | None]:
    """Queue an async D2H DMA into pinned CPU memory and record a completion CUDA event."""
    if tokens.device.type == "cpu":
        return tokens, None
    # Page-locked ("pinned") CPU RAM lets GPU DMA copy asynchronously without stalling Python
    host = torch.empty(tokens.shape, dtype=tokens.dtype, pin_memory=True)
    host.copy_(tokens, non_blocking=True)
    done = torch.cuda.Event()
    done.record()  # stream checkpoint so collect() waits ONLY until these exact bytes arrive
    return host, done



class Engine:
    """
    Paged LLM inference engine driven via EngineConfig ablation flags.

    Exposes four methods shared by benchmarks, tests, and server.py:
        add_request(req) -> None
        step() -> list[TokenEvent]
        has_unfinished() -> bool
        abort(req_id) -> None

    Naive:     
    _step_sync waits for each step's sampled tokens on CPU
    before scheduling the next step.

    Optimised: 
    _step_overlap launches step N+1 onto GPU FIRST, 
    hiding CPU collect/schedule behind GPU compute.

    Toggle:    
    EngineConfig.overlap = False | True 
    """

    def __init__(self, runner: ModelRunner, config: EngineConfig, eos_ids: tuple[int, ...]):
        """Wire BlockManager and Scheduler around `runner` using `config` toggles."""
        self.runner = runner
        self.config = config
        self.eos_ids = eos_ids
        blocks = BlockManager(runner.n_pages, config.page_size, config.prefix_caching)
        self.scheduler = Scheduler(blocks, config.token_budget, config.max_batch_size, config.static_batch)
        self.in_flight: InFlight | None = None  # holds previous step's receipt under overlap=True
        self.live: dict[int | str, Sequence] = {}

    def add_request(self, req: Request) -> None:
        """Validate length against max_len and pool capacity, then queue the request."""
        n_tokens = len(req.prompt_ids) + req.max_tokens
        blocks = self.scheduler.blocks
        if n_tokens > self.config.max_len or blocks.pages_for(n_tokens) > blocks.n_pages:
            raise ValueError(f"request {req.req_id}: {n_tokens} tokens exceed max_len {self.config.max_len} "
                             f"or pool of {blocks.n_pages} pages")
        seq = Sequence(req, self.eos_ids)
        self.live[req.req_id] = seq
        self.scheduler.add(seq)

    def abort(self, req_id: int | str) -> None:
        """Cancel a live request immediately and release its KV pages."""
        seq = self.live.pop(req_id, None)
        if seq is None or seq.finished:
            return
        seq.finished = True
        self.scheduler.finish(seq)

    def has_unfinished(self) -> bool:
        """True while any request is waiting, running, or has a token still in flight."""
        # `or self.in_flight is not None` ensures the final overlap step drains cleanly
        return self.scheduler.has_unfinished() or self.in_flight is not None

    def _step_sync(self, work: list[tuple[Sequence, int]]) -> list[TokenEvent]:
        """Simple synchronous path: launch GPU work and collect its tokens right away."""
        flight = self.launch(work) if work else None
        return self.collect(flight) if flight else []

    def launch(self, work: list[tuple[Sequence, int]]) -> InFlight | None:
        """
        Queue forward + sampling + async D2H copy on GPU without waiting for tokens on CPU

        1. Run `runner.forward(work)` on GPU (CUDA graph replay if decode-only, else packed eager).
        2. Find `rows` whose prompt/decode just completed (`n_computed + n_new == len(tokens)`),
        advance `seq.n_computed`, and hash any newly full CPU-known prefix pages.
        3. Sample next token IDs ON GPU (`sample()`) without calling `.tolist()` or `.item()`.
        4. Stash sampled tokens in GPU `runner.future[0..R-1]` (`remember()`) and append negative
        placeholders `-(slot + 1)` on CPU (`add_in_flight`) so Step N+1 can launch immediately.
        5. Queue async pinned-RAM D2H copy + `cuda.Event` (`start_copy`) and return `InFlight`.
        """
        logits = self.runner.forward(work)
        # Only requests finishing their prompt/decode are ready to sample (mid-chunk prefills aren't)
        rows = [i for i, (seq, n_new) in enumerate(work) if seq.n_computed + n_new == len(seq.tokens)]
        for seq, n_new in work:
            seq.n_computed += n_new
            self.scheduler.computed(seq)
        if not rows:
            return None
        seqs = [work[i][0] for i in rows]
        # Skip GPU fancy-indexing when all rows in `work` are ready (common decode-only path)
        selected = logits if len(rows) == len(work) else logits[on_device(rows, logits)]
        tokens = sample(selected, seqs)  # stays on GPU (zero host sync!)
        slots = self.runner.remember(tokens)  # stash into GPU self.future[0..R-1]
        positions = [seq.add_in_flight(slot) for seq, slot in zip(seqs, slots)]
        host, done = start_copy(tokens)  # async GPU -> pinned CPU DMA
        return InFlight(seqs, positions, host, done)

    def collect(self, flight: InFlight) -> list[TokenEvent]:
        """
        Wait on `flight.done`, resolve placeholders with real ids, and free finished requests
        
        1. Call `flight.done.synchronize()` to wait ONLY until this step's pinned DMA transfer lands.
        2. For each `(seq, position, token)`: skip `if seq.finished` (drops the 1 extra speculative row
        launched under overlap right before CPU discovered EOS or `abort()`).
        3. Replace placeholder at `position` with real `token` (`seq.resolve`), register any newly
        CPU-known full pages in PrefixCache (`scheduler.computed`), and emit `TokenEvent`.
        4. If `seq.finished`, release its KV pages (`scheduler.finish`) and remove from `self.live`.
          """
        if flight.done is not None:
            flight.done.synchronize()  # blocks ONLY until this step's pinned D2H copy finishes
        events = []
        for seq, position, token in zip(flight.seqs, flight.positions, flight.tokens.tolist()):
            if seq.finished:
                continue  # dropped: already ended on EOS or aborted a step earlier under overlap
            seq.resolve(position, token)
            self.scheduler.computed(seq)  # pages that held `-1` can now be hashed in PrefixCache
            events.append(TokenEvent(seq.req.req_id, token, seq.finished))
            if seq.finished:
                self.scheduler.finish(seq)
                self.live.pop(seq.req.req_id, None)
        return events

    def _step_overlap(self, work: list[tuple[Sequence, int]]) -> list[TokenEvent]:
        """
        Overlapped path: launch step N+1 on GPU FIRST, then collect step N's arrived tokens.
    
        1. Queue Step N+1 onto GPU (`launch(work)`) while Step N's D2H copy finishes in parallel.
        2. Swap `previous, self.in_flight = self.in_flight, launched` (Turn 0 returns `[]`; final
            drain turn passes `work=[]` -> `launched=None` and collects the last `previous`).
        3. Synchronize and emit tokens for `previous` while GPU is already executing `launched`.
          """
        launched = self.launch(work) if work else None
        previous, self.in_flight = self.in_flight, launched
        return self.collect(previous) if previous else []

    def step(self) -> list[TokenEvent]:
        """Schedule one step and run either synchronous or overlapped GPU execution."""
        plan = self.scheduler.schedule()
        work = plan.decode + plan.prefill
        return self._step_overlap(work) if self.config.overlap else self._step_sync(work)

    def describe(self) -> dict:
        """Return active ablation flags and KV pool geometry for benchmark env.json."""
        return {
            "static_batch": self.config.static_batch,
            "token_budget": self.config.token_budget,
            "attn_backend": self.config.attn_backend,
            "prefix_caching": self.config.prefix_caching,
            "cuda_graphs": self.runner.graph_stats(),
            "overlap": self.config.overlap,
            "compile": self.config.compile,
            "max_batch_size": self.config.max_batch_size,
            "kv": self.runner.cache.describe(),
        }

def on_device(rows: list[int], like: Tensor) -> Tensor:
    """Copy row indices to `like.device` asynchronously without host sync."""
    return torch.tensor(rows, dtype=torch.long).to(like.device, non_blocking=True)

def build_engine(model: Qwen3ForCausalLM, model_dir: Path, config: EngineConfig) -> Engine:
    """Wrap an already-loaded model in a fresh Engine (avoids reloading weights between runs)."""
    return Engine(ModelRunner(model, config), config, load_eos_ids(model_dir))

def load_engine(config: EngineConfig) -> Engine:
    """Load Qwen3 from local cache and construct a ready Engine."""
    model_dir = find_model_dir(config.model_id)
    return build_engine(load_model(model_dir, config.dtype), model_dir, config)