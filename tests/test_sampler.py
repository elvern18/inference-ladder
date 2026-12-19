"""Layer 2 tests: EngineConfig validation, Request/Sequence stop rules, and sampler determinism."""

import pytest
import torch

from inference_ladder.config import EngineConfig, config_from
from inference_ladder.request import Request, Sequence, placeholder
from inference_ladder.sampler import sample, top_p_filter
from tests.helpers import EOS_IDS


def test_engine_config_validation_and_cli_parsing():
    cfg = config_from(["static_batch=true", "token_budget=1000000", "attn_backend=gather", "cuda_graphs=false",
                       "n_pages=64"])
    assert cfg.static_batch is True and cfg.token_budget == 1_000_000
    assert cfg.attn_backend == "gather" and cfg.cuda_graphs is False and cfg.n_pages == 64
    with pytest.raises(ValueError, match="cuda_graphs=True requires attn_backend='triton'"):
        EngineConfig(attn_backend="gather", cuda_graphs=True)
    with pytest.raises(ValueError, match="attn_backend"):
        EngineConfig(attn_backend="invalid")


def test_sequence_stop_rules_and_in_flight_trimming():
    seq = Sequence(Request("a", [10, 20], max_tokens=3), EOS_IDS)
    pos0 = seq.add_in_flight(0)
    pos1 = seq.add_in_flight(1)
    assert seq.tokens[-2:] == [placeholder(0), placeholder(1)] and seq.n_in_flight == 2 and seq.n_known == 2
    seq.resolve(pos0, EOS_IDS[0])  # EOS stops early and trims the speculatively launched pos1
    assert seq.finished and seq.tokens == [10, 20, EOS_IDS[0]] and seq.n_in_flight == 0

    seq_ignore = Sequence(Request("b", [10, 20], max_tokens=2, ignore_eos=True), EOS_IDS)
    seq_ignore.append(EOS_IDS[0])
    assert not seq_ignore.finished
    seq_ignore.append(99)
    assert seq_ignore.finished and seq_ignore.tokens == [10, 20, EOS_IDS[0], 99]


def test_greedy_and_top_p_filter():
    logits = torch.tensor([[1.0, 5.0, 2.0], [9.0, 3.0, 8.0]])
    seqs = [Sequence(Request(0, [1], 4, temperature=0.0), EOS_IDS),
            Sequence(Request(1, [2], 4, temperature=0.0), EOS_IDS)]
    assert sample(logits, seqs).tolist() == [1, 0]

    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    kept = top_p_filter(probs, 0.75)  # keeps 0.5 and 0.3 (mass_above = 0.0, 0.5 < 0.75; 0.8 >= 0.75 dropped)
    assert kept[2] == 0.0 and kept[3] == 0.0 and torch.isclose(kept.sum(), torch.tensor(1.0))
    tiny = top_p_filter(probs, 1e-6)  # best token always survives
    assert tiny[0] == 1.0 and tiny[1:].sum() == 0.0


def test_seeded_sampling_is_deterministic_and_batch_independent():
    logits = torch.tensor([[1.2, 2.5, 2.4, 0.3, 1.9], [0.1, 0.2, 0.3, 0.4, 0.5]])
    a = Sequence(Request("a", [1], 8, temperature=0.9, top_p=0.9, seed=42), EOS_IDS)
    b = Sequence(Request("b", [2], 8, temperature=0.9, top_p=0.9, seed=99), EOS_IDS)
    a_alone = Sequence(Request("a2", [1], 8, temperature=0.9, top_p=0.9, seed=42), EOS_IDS)
    batch_draws = [int(sample(logits, [a, b])[0]) for _ in range(10)]
    solo_draws = [int(sample(logits[:1], [a_alone])[0]) for _ in range(10)]
    assert batch_draws == solo_draws
