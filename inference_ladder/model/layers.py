"""
The small layers inside every Qwen3 block: RMSNorm, RoPE and the SwiGLU MLP.
"""


import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import ops as model_ops
from .ops import rotate_half  # re-exported for direct imports and Layer 1 compatibility

class RMSNorm(nn.Module):
    ops = model_ops.EAGER

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor, residual: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        """Normalize x [..., dim]; if `residual` is provided, 
        return (norm(x + residual), x + residual)."""
        if residual is None:
            return self.ops.rms_norm(x, self.weight, self.eps)
        return self.ops.add_rms_norm(x, residual, self.weight, self.eps)

class RotaryEmbedding(nn.Module):
    """RoPE: turn q and k by an angle that grows with the token's position."""

    ops = model_ops.EAGER

    def __init__(self, head_dim: int, max_positions: int, theta: float):
        """Build the cos and sin tables once: [max_positions, head_dim] each"""
        super().__init__()
        pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu")
        inv_freq = 1.0 / theta ** (pair_index / head_dim)  # [64]
        positions = torch.arange(max_positions, dtype=torch.float32)  # on the model's device
        angles = positions[:, None] * inv_freq.to(positions.device)  # [max_positions, 64]
        angles = torch.cat([angles, angles], dim=-1)  # [max_positions, 128]: pair i uses i and i + 64
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, positions: Tensor, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        """Rotate q [..., 16, 128] and k [..., 8, 128] at `positions` [...] int64."""
        return self.ops.rope(q, k, self.cos, self.sin, positions)

class MLP(nn.Module):
    """ 
    SwiGLU feed-forward
    hidden 1,024 -> 3,072 -> 1,024:

    out = down_proj( 
        silu(gate_proj(x)) * up_proj(x) 
    )
    """
    
    ops = model_ops.EAGER

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)  # [3072, 1024]
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)  # [3072, 1024]
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)  # [1024, 3072]

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.ops.silu_mul(self.gate_proj(x), self.up_proj(x)))
