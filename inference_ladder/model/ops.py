"""Per-layer elementwise math: RMSNorm (+ fused residual add), RoPE, and SwiGLU gate.

Run eagerly, these launch 5-15 small kernels per block; under torch.compile (Layer 6),
Inductor fuses each into 1-2 kernels shared across all 28 layers.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor

def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    '''
    normalise x [..., dim] in fp32, cast back to x.dtype, scale by weight [dim]
    '''
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return weight * x32.to(x.dtype)

def add_rms_norm(x: Tensor, residual: Tensor, weight: Tensor, eps: float) \
    -> tuple[Tensor, Tensor]:
    """
    add branch output `x` into `residual`, 
    then RMSNorm the sum: returns (normed, sum).
    """
    total = x + residual
    return rms_norm(total, weight, eps), total


def rotate_half(x: Tensor) -> Tensor:
    """Swap halves [a, b] -> [-b, a] over the last dimension (head_dim=128)."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

def silu_mul(gate: Tensor, up: Tensor) -> Tensor:
    """SwiGLU activation silu(gate) * up over [..., 3072] tensors."""
    return F.silu(gate) * up

def rope(q: Tensor, k: Tensor, cos_table: Tensor, sin_table: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Apply rotary position embeddings to q [..., 16, 128] and k [..., 8, 128]."""
    cos = cos_table[positions].unsqueeze(-2).to(q.dtype)  # [..., 1, 128]
    sin = sin_table[positions].unsqueeze(-2).to(q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin

EAGER = SimpleNamespace(rms_norm=rms_norm, add_rms_norm=add_rms_norm, \
    rope=rope, silu_mul=silu_mul)
_compiled: SimpleNamespace | None = None


def compiled() -> SimpleNamespace:
    """
    Return torch.compile wrappers 
    (created once per process and shared by all 28 layers).

    note:
    emulate_precision_casts preserves exact BF16 rounding steps so compiled
    outputs stay aligned with eager and Hugging Face.
    """
    global _compiled
    if _compiled is None:
        torch._inductor.config.emulate_precision_casts = True
        torch._dynamo.config.recompile_limit = 32
        # builds a computation graph and writes a new fused Triton kernel on the fly

        # Each of the 4 functions becomes its own fused kernel — fusing the 2–10 tiny
        # internal ops INSIDE that function (e.g. add + float + pow + mean + rsqrt + bf16 + *w
        # inside add_rms_norm) ie every internal op (including `add`) is a tiny kernel 
        # so intermediate tensors stay in SRAM instead of bouncing to HBM.
        # SimpleNamespace just bundles all 4 compiled function handles into one toolbox.

        # this means that there will be less HBM bandwidth
        # without this, 4 kernels will read and write to HBM 4x
        # recall that kernel output is always written back to HBM cause kernel is a single GPU program
        # 1. TorchDynamo traces your Python function into a static computational graph (FX graph).
        # 2. TorchInductor merges fusible elementwise/reduction ops and generates a single @triton.jit kernel 
        # 3. Triton / ptxas compiles that generated kernel into a real NVIDIA .cubin binary cached in /tmp/triton_cache.
        wrap = lambda fn: torch.compile(fn, fullgraph=True)  # noqa: E731
        _compiled = SimpleNamespace(
            rms_norm=wrap(rms_norm), add_rms_norm=wrap(add_rms_norm),
            rope=wrap(rope), silu_mul=wrap(silu_mul),
        )
    return _compiled
