"""Rung 0: our Qwen3 against Hugging Face's, layer by layer (CPU) and end to end (GPU)."""

import gc

import pytest
import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen3 import modeling_qwen3 as hf

from inference_ladder.model.attention import Attention
from inference_ladder.model.config import load_config
from inference_ladder.model.layers import MLP, RMSNorm, RotaryEmbedding
from inference_ladder.model.loader import load_model
from tests.reference import TIE_GAP, compare_greedy

FP32_LOGITS_TOL = 2e-3  # measured max |diff| on Dec 12 was well under this; see the rung-0 note


@pytest.fixture(scope="module")
def hf_config(model_dir):
    """Hugging Face's config object for Qwen3-0.6B, set to use SDPA."""
    config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True)
    config._attn_implementation = "sdpa"
    return config


def test_config_values(model_dir):
    cfg = load_config(model_dir)
    assert (cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size) == (28, 1024, 3072)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (16, 8, 128)
    assert (cfg.vocab_size, cfg.rope_theta, cfg.rms_norm_eps) == (151936, 1_000_000, 1e-6)
    assert cfg.tie_word_embeddings


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_hf(dtype):
    ours, theirs = RMSNorm(1024, 1e-6), hf.Qwen3RMSNorm(1024, eps=1e-6)
    weight = torch.randn(1024)
    ours.weight.data.copy_(weight)
    theirs.weight.data.copy_(weight)
    x = torch.randn(3, 7, 1024).to(dtype) * 4
    torch.testing.assert_close(ours.to(dtype)(x), theirs.to(dtype)(x), atol=0, rtol=0)


def test_rope_matches_hf(hf_config):
    ours = RotaryEmbedding(128, 64, 1_000_000)
    positions = torch.tensor([[0, 1, 2, 3, 40, 63]])
    q, k = torch.randn(1, 6, 16, 128), torch.randn(1, 6, 8, 128)
    cos, sin = hf.Qwen3RotaryEmbedding(hf_config)(q, positions)
    want_q, want_k = hf.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
    got_q, got_k = ours(positions, q, k)
    torch.testing.assert_close(got_q, want_q, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(got_k, want_k, atol=1e-6, rtol=1e-6)


def test_mlp_matches_hf(hf_config):
    theirs = hf.Qwen3MLP(hf_config)
    ours = MLP(1024, 3072)
    ours.load_state_dict(theirs.state_dict())
    x = torch.randn(5, 1024)
    torch.testing.assert_close(ours(x), theirs(x), atol=1e-6, rtol=1e-6)


def test_attention_matches_hf(hf_config, model_dir):
    """Random weights, including the q/k norm scales, so QK-norm's place before RoPE matters."""
    torch.manual_seed(0)
    theirs = hf.Qwen3Attention(hf_config, layer_idx=0)
    for norm in (theirs.q_norm, theirs.k_norm):
        norm.weight.data.uniform_(0.5, 2.0)
    ours = Attention(load_config(model_dir), RotaryEmbedding(128, 64, 1_000_000))
    ours.load_state_dict(theirs.state_dict(), strict=False)
    x, positions = torch.randn(2, 9, 1024), torch.arange(9).expand(2, 9)
    cos, sin = hf.Qwen3RotaryEmbedding(hf_config)(x, positions)
    want, _ = theirs(x, position_embeddings=(cos, sin), attention_mask=None)
    torch.testing.assert_close(ours(x, positions), want, atol=1e-5, rtol=1e-5)


def test_checkpoint_stores_the_tied_head_twice(model_dir):
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
        assert len(list(f.keys())) == 311
        assert torch.equal(f.get_tensor("lm_head.weight"), f.get_tensor("model.embed_tokens.weight"))


@pytest.fixture(scope="module")
def model_fp32(model_dir):
    model = load_model(model_dir, torch.float32)
    yield model
    del model
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def model_bf16(model_dir):
    model = load_model(model_dir, torch.bfloat16)
    yield model
    del model
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.slow
def test_loader_keeps_one_tensor_for_head_and_embedding(model_bf16):
    assert model_bf16.lm_head.weight is model_bf16.model.embed_tokens.weight
    assert sum(p.numel() for p in model_bf16.parameters()) == 596_049_920  # 440,466,432 + 155,582,464 + 1,024


@torch.inference_mode()
def all_logits(model, ids: list[int]) -> torch.Tensor:
    """Our logits at every position of one prompt: [T, 151936] float32 on the CPU."""
    hidden = model(torch.tensor([ids], device="cuda"))
    return model.compute_logits(hidden)[0].cpu()


@pytest.mark.slow
def test_logits_fp32_close_to_hf(model_fp32, short_prompts, hf_short):
    for name, ids in short_prompts.items():
        diff = (all_logits(model_fp32, ids) - hf_short["fp32"][name]).abs().max().item()
        print(f"fp32 {name}: max |logit diff| = {diff:.2e}")
        assert diff < FP32_LOGITS_TOL, name


@pytest.mark.slow
def test_logits_bf16_same_argmax_as_hf(model_bf16, short_prompts, hf_short):
    for name, ids in short_prompts.items():
        ours, theirs = all_logits(model_bf16, ids), hf_short["bf16"][name]
        top2 = theirs.topk(2, dim=-1).values  # [T, 2]
        differs = ours.argmax(-1) != theirs.argmax(-1)
        assert (top2[differs, 0] - top2[differs, 1] <= TIE_GAP).all(), name


@torch.inference_mode()
def greedy_no_cache(model, ids: list[int], n: int) -> list[int]:
    """n greedy tokens, one full forward over the whole sequence per token (no cache yet)."""
    tokens = list(ids)
    for _ in range(n):
        hidden = model(torch.tensor([tokens], device="cuda"))
        tokens.append(int(model.compute_logits(hidden[0, -1]).argmax()))
    return tokens[len(ids):]


@pytest.mark.slow
def test_greedy_32_tokens_bf16_match_hf(model_bf16, short_prompts, hf_short):
    """BF16 by the tie rule: Hugging Face's generate uses its KV cache, so its matmuls have
    other shapes than our full recompute, and BF16 rounding differs at near-ties."""
    for name, ids in short_prompts.items():
        want, gaps = hf_short["greedy32_bf16"][name]
        verdict, at = compare_greedy(greedy_no_cache(model_bf16, ids, 32), want, gaps)
        print(f"greedy bf16 {name}: {verdict} (first mismatch at {at})")
        assert verdict != "fail", name


@pytest.mark.slow
def test_greedy_32_tokens_fp32_exactly_match_hf(model_fp32, short_prompts, hf_short):
    """float32 rounds about 65,000 times finer than BF16, so all 32 tokens must match exactly."""
    for name, ids in short_prompts.items():
        want, _ = hf_short["greedy32_fp32"][name]
        assert greedy_no_cache(model_fp32, ids, 32) == want, name
