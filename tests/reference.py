"""The yardstick: Hugging Face's own Qwen3, its results cached on disk, and the tie rule."""

import gc
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
import transformers

CACHE_DIR = Path(__file__).parent / ".cache"
EOS_IDS = (151645, 151643)  # <|im_end|>, <|endoftext|>, from generation_config.json
TIE_GAP = 0.125  # one BF16 step for logits between 16 and 32


@contextmanager
def hf_model(model_dir: Path, dtype: torch.dtype):
    """Load transformers' Qwen3 on the GPU for the duration of a with-block, then free it.

    Key point: the reference is Hugging Face's code, not ours, so a bug in our
    model can't hide in both sides of the comparison.
    """
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="sdpa", local_files_only=True,
    ).cuda().eval()
    try:
        yield model
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def hf_logits(model, prompt_ids: list[int]) -> torch.Tensor:
    """Logits at every position of one prompt: [T, 151936] float32, on the CPU."""
    ids = torch.tensor([prompt_ids], device="cuda")
    return model(ids, use_cache=False).logits[0].float().cpu()


@torch.inference_mode()
def hf_greedy(model, prompt_ids: list[int], max_tokens: int, ignore_eos: bool) -> tuple[list[int], list[float]]:
    """Hugging Face's generate(do_sample=False) for one prompt alone.

    Returns:
        tokens: the generated ids (an end token included, if it stopped on one).
        gaps:   per generated token, HF's top-1 minus top-2 logit at that step.
    """
    config = transformers.GenerationConfig(
        do_sample=False, max_new_tokens=max_tokens, pad_token_id=EOS_IDS[1],
        eos_token_id=None if ignore_eos else list(EOS_IDS),
        output_logits=True, return_dict_in_generate=True,
    )
    ids = torch.tensor([prompt_ids], device="cuda")
    out = model.generate(ids, generation_config=config)
    tokens = out.sequences[0, len(prompt_ids):].tolist()
    top2 = [step[0].float().topk(2).values for step in out.logits]
    return tokens, [float(t[0] - t[1]) for t in top2]


def cached(name: str, key: object, compute):
    """Return compute()'s result, stored in tests/.cache/ under a hash of `key`.

    Key point: the key holds the prompt ids and the library versions, so a
    changed prompt or a new transformers recomputes instead of reusing stale numbers.
    """
    full_key = json.dumps([key, torch.__version__, transformers.__version__], sort_keys=True)
    digest = hashlib.sha1(full_key.encode()).hexdigest()[:16]
    path = CACHE_DIR / f"{name}-{digest}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)  # tensors, lists and numbers only
    result = compute()
    CACHE_DIR.mkdir(exist_ok=True)
    torch.save(result, path)
    return result


@dataclass
class GreedyReport:
    """Exact, tie and fail counts over a set of requests, with one line per non-exact one."""

    exact: int = 0
    tie: int = 0
    fail: int = 0
    lines: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """One line: 'exact 14 · tie 1 · fail 0'."""
        return f"exact {self.exact} · tie {self.tie} · fail {self.fail}"


def compare_greedy(got: list[int], want: list[int], gaps: list[float]) -> tuple[str, int]:
    """Judge one request's greedy tokens against Hugging Face's, by the tie rule.

    Args:
        got:  the engine's tokens.
        want: Hugging Face's tokens for the same prompt alone.
        gaps: Hugging Face's top-1 minus top-2 logit at each of its steps.

    Returns:
        ("exact" | "tie" | "fail", index of the first mismatch or -1).

    Key point: batching and kernel choice change the rounding. Where Hugging Face's
    top two logits are within one BF16 step (0.125), either token is a fair answer,
    so the first mismatch there is a tie and the rest of the request isn't compared.
    A mismatch with a larger gap is a bug.
    """
    for i, (a, b) in enumerate(zip(got, want)):
        if a != b:
            return ("tie" if gaps[i] <= TIE_GAP else "fail"), i
    if len(got) != len(want):
        return "fail", min(len(got), len(want))
    return "exact", -1


def judge_all(got: dict, want: dict) -> GreedyReport:
    """Run compare_greedy over every request id in `want`; got/want map id -> tokens / (tokens, gaps)."""
    report = GreedyReport()
    for req_id, (tokens, gaps) in want.items():
        verdict, at = compare_greedy(got.get(req_id, []), tokens, gaps)
        setattr(report, verdict, getattr(report, verdict) + 1)
        if verdict != "exact":
            report.lines.append(f"{req_id}: {verdict} at token {at} (HF gap {gaps[at] if at < len(gaps) else 'n/a'})")
    return report
