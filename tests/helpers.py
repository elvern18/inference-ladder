"""Test helpers: staggered request drivers, fake CPU runner, and synthetic sequence builders."""

import torch

from inference_ladder.request import Request, Sequence

EOS_IDS = (151645, 151643)


class FakeRunner:
    """Deterministic CPU runner: predicts token (last_token + 1) % vocab for every request.

    Key point: lets us test Engine, overlap, preemption, and HTTP streaming on CPU
    in milliseconds without loading Qwen3 or touching the GPU.
    """

    def __init__(self, n_pages: int = 32, vocab_size: int = 200_000, step_delay: float = 0.0):
        self.n_pages = n_pages
        self.vocab_size = vocab_size
        self.step_delay = step_delay
        self.future: dict[int, int] = {}
        self.calls: list[list[tuple[str | int, int]]] = []

    def forward(self, work: list[tuple[Sequence, int]]) -> torch.Tensor:
        """Return [B, vocab] logits peaking at (last_computed_token + 1) % vocab."""
        if self.step_delay:
            import time
            time.sleep(self.step_delay)
        self.calls.append([(seq.req.req_id, n_new) for seq, n_new in work])
        logits = torch.full((len(work), self.vocab_size), -10.0)
        for row, (seq, n_new) in enumerate(work):
            tok = seq.tokens[seq.n_computed + n_new - 1]
            if tok < 0:
                tok = self.future[-tok - 1]
            logits[row, (tok + 1) % self.vocab_size] = 10.0
        return logits

    def remember(self, tokens: torch.Tensor) -> list[int]:
        """Store sampled tokens in the CPU future map for overlap placeholder resolution."""
        self.future = {i: int(t) for i, t in enumerate(tokens.tolist())}
        return list(range(len(tokens)))


def run_with_arrivals(engine, requests: list[Request], up_front: int, every: int, max_steps: int = 100_000) -> dict:
    """Add `up_front` requests, then one more every `every` steps until all finish."""
    pending = list(requests)
    for req in pending[:up_front]:
        engine.add_request(req)
    pending = pending[up_front:]
    out, step = {}, 0
    while pending or engine.has_unfinished():
        assert step < max_steps, "engine stopped making progress"
        if pending and step % every == 0:
            engine.add_request(pending.pop(0))
        for ev in engine.step():
            out.setdefault(ev.req_id, []).append(ev.token_id)
        step += 1
    return out


def running_seq(name, tokens: list[int], n_computed: int, pages: list[int], max_tokens: int = 8) -> Sequence:
    """Construct a mid-run Sequence with `n_computed` cached tokens and `block_table=pages`."""
    seq = Sequence(Request(name, tokens, max_tokens), EOS_IDS)
    seq.n_computed, seq.block_table = n_computed, list(pages)
    return seq
