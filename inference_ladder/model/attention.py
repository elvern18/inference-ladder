

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention.varlen import varlen_attn

from ..kernels.paged_attention import paged_attention
from .config import ModelConfig
from .layers import RMSNorm, RotaryEmbedding

if TYPE_CHECKING:
    from ..batch import FlatBatch

class Attention(nn.Module):
    """Grouped-query attention with Qwen3's per-head q/k norm. Sizes for Qwen3-0.6B:

        x [B, T, 1024]
         ├─ q_proj → [B, T, 2048] → [B, T, 16, 128] → q_norm ─┐
         ├─ k_proj → [B, T, 1024] → [B, T,  8, 128] → k_norm ─┴─ RoPE → q, k
         └─ v_proj → [B, T, 1024] → [B, T,  8, 128] ─────────────────── v
         
        causal attention, 16 query heads over 8 KV heads → [B, T, 16, 128]
         → [B, T, 2048] → o_proj → [B, T, 1024]
    """

    def __init__(self, cfg: ModelConfig, rope: RotaryEmbedding, layer: int = 0):
        super().__init__()
        self.layer = layer 
        self.n_heads = cfg.num_attention_heads  # 16
        self.n_kv_heads = cfg.num_key_value_heads  # 8
        self.head_dim = cfg.head_dim  # 128
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.rope = rope

    def forward(self, x: Tensor, positions: Tensor, batch: FlatBatch | None = None) -> Tensor:
        q, k, v = self.project_qkv(x, positions)
        if batch is None:
            out = causal_attention(q, k, v)
        else:
            batch.cache.write(self.layer, batch.slot_mapping, k, v)
            out = paged_dispatch(q, k, v, batch, self.layer)
        return self.o_proj(out.flatten(-2))

    def project_qkv(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x [..., 1024] -> q [..., 16, 128], k [..., 8, 128], v [..., 8, 128], with QK-norm and RoPE."""
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.n_heads, self.head_dim)))
        k = self.k_norm(self.k_proj(x).unflatten(-1, (self.n_kv_heads, self.head_dim)))
        v = self.v_proj(x).unflatten(-1, (self.n_kv_heads, self.head_dim))
        q, k = self.rope(positions, q, k)
        return q, k, v


def causal_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """
    Casual Attention: softmax(q @ k.T / sqrt(128)) @ v, which casual mask

    Args:
        q: [B, T, 16, 128]; k, v: [B, T, 8, 128].

    Returns:
        [B, T, 16, 128].

    fyi, grouped-query attention. Query heads 2h and 2h+1 share KV head h,
    so K and V are half the size of Q
    
    `enable_gqa=True` lets SDPA pair them up without copying K and V.
    """
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),  # heads first: [B, H, T, 128]
        is_causal=True, enable_gqa=True,
    )
    return out.transpose(1, 2)

def paged_dispatch(q: Tensor, k: Tensor, v: Tensor, batch: FlatBatch, layer: int) -> Tensor:
    """Route packed attention to either PyTorch 'gather' or in-place 'triton' backend."""
    if batch.attn_backend == "gather":
        gk, gv = batch.cache.gather(layer, batch.page_ids)
        return gather_attention(q, gk, gv, batch)
    return triton_attention(q, k, v, batch, layer)


def single_causal_sdpa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Single-sequence causal GQA: q [Lq, 16, 128] are the last Lq positions of k, v [Lk, 8, 128]."""
    lq, lk = q.shape[0], k.shape[0]
    allowed = torch.arange(lk, device=q.device)[None, :] <= torch.arange(lq, device=q.device)[:, None] + lk - lq
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
        attn_mask=allowed, enable_gqa=True,
    )
    return out.transpose(0, 1)


def gather_attention(q: Tensor, k: Tensor, v: Tensor, batch: FlatBatch) -> Tensor:
    """Packed attention over gathered contiguous pages: FlashAttention varlen on CUDA 16-bit, SDPA on CPU/fp32.

    Args:
        q: [N, 16, 128] packed new queries.
        k, v: [P * page_size, 8, 128] gathered pages concatenated per request.
        batch: cu_seq_q, cu_seq_k, context_lens, max_q, max_context.
    """
    if q.is_cuda and q.dtype != torch.float32:
        return varlen_attn(q, k, v, batch.cu_seq_q, batch.cu_seq_k, batch.max_q, batch.max_context,
                           window_size=(-1, 0), enable_gqa=True, seqused_k=batch.context_lens)
    cu_q, cu_k, lens = batch.cu_seq_q.tolist(), batch.cu_seq_k.tolist(), batch.context_lens.tolist()
    parts = [single_causal_sdpa(q[cu_q[i]:cu_q[i + 1]], k[cu_k[i]:cu_k[i] + lk], v[cu_k[i]:cu_k[i] + lk])
             for i, lk in enumerate(lens)]
    return torch.cat(parts, dim=0)


def triton_attention(q: Tensor, k: Tensor, v: Tensor, batch: FlatBatch, layer: int) -> Tensor:
    """In-place paged attention: cached requests via Triton kernel, fresh prompts via varlen_attn.

    Key point: fresh zero-cached prompts have no scattered history, so routing them
    through varlen_attn matches Hugging Face's FlashAttention BF16 rounding on prefill.
    """
    n, rows = batch.n_paged, batch.paged_rows
    parts = []
    if n:
        parts.append(paged_attention(q[:rows], batch.cache.k[layer], batch.cache.v[layer], batch.block_tables[:n],
                                     batch.cu_seq_q[:n + 1], batch.context_lens[:n], batch.max_q))
    if rows < q.shape[0]:
        parts.append(varlen_attn(q[rows:], k[rows:], v[rows:], batch.cu_seq_fresh, batch.cu_seq_fresh,
                                 batch.max_fresh, batch.max_fresh, window_size=(-1, 0), enable_gqa=True))
    return torch.cat(parts) if len(parts) > 1 else parts[0]
