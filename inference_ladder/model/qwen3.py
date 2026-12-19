import torch
from torch import Tensor, nn

from . import ops
from .attention import Attention
from .config import ModelConfig
from .layers import MLP, RMSNorm, RotaryEmbedding

class DecoderLayer(nn.Module):
    '''
    in every block, 

    1. x -> layernorm -> self_attn -> (+x) -> h 
    2. h -> layernorm -> mlp -> (+h) -> out 
    '''

    def __init__(self, cfg: ModelConfig, rope: RotaryEmbedding, layer: int = 0):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, rope, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: Tensor, residual: Tensor, positions: Tensor,
        batch = None) -> tuple[Tensor, Tensor]:
        """
        x: [B, T, 1024]
        positions: [B, T] -> [B, T, 1024]
        """
        x, residual = self.input_layernorm(x, residual)
        x = self.self_attn(x, positions, batch)
        x, residual = self.post_attention_layernorm(x, residual)
        return self.mlp(x), residual


class Qwen3Model(nn.Module):
    """
    1. token embeddings
    2. 28 decoder layers
    3. final norm
    """

    def __init__(self, cfg: ModelConfig):
        """
        Build every layer,
        one RoPE table is shared by all 28
        """
        super().__init__()
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)  # [151936, 1024]
        self.layers = nn.ModuleList(DecoderLayer(cfg, self.rope, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Qwen3ForCausalLM(nn.Module):
    """
    Separating Qwen3CasualLM from Qwen3Model to follow how huggingface does it 

    Flow: 
    input_ids [B, T] 
    -> embed_tokens [B, T, 1024] 
    -> 28 layers 
    -> final norm
    -> hidden [B, T, 1024]
    -> lm_head
    -> logits [..., 151936]
    """

    def __init__(self, cfg: ModelConfig):
        """The stack plus the LM head. With tied embeddings the loader makes them one tensor."""
        super().__init__()
        self.cfg = cfg
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)  # [151936, 1024]

    def forward(self, input_ids: Tensor, positions: Tensor | None = None, 
        batch = None) -> Tensor:
        """
        Run all 28 layers and final norm, returning hidden states `[*input_ids.shape, 1024]` 

        Args:
            input_ids: [B, T] int64 token ids.

        Returns:
            hidden: [B, T, 1024], after the final norm (not logits yet).

        `positions`:
        - torch.arange(5) makes [0, 1, 2, 3, 4]
        - expand_as(input_ids) broadcasts it into shape [2, 5]:
        positions [B=2, T=5]:
        seq 0:  [ 0, 1, 2, 3, 4 ]
        seq 1:  [ 0, 1, 2, 3, 4 ]
        
        """
        if positions is None:
            positions = torch.arange(input_ids.shape[-1], device=input_ids.device).expand_as(input_ids)
        h = self.model.embed_tokens(input_ids)
        residual = torch.zeros_like(h)
        for layer in self.model.layers:
            h, residual = layer(h, residual, positions, batch)
        return self.model.norm(h, residual)[0]

            

    def compute_logits(self, hidden: Tensor) -> Tensor:
        """
        Args:
            hidden: [..., 1024], the rows you want to predict from.

        Returns:
            logits [..., 151936] in float32.

        """
        return self.lm_head(hidden).float()

    def use_compiled(self, on: bool) -> None:
        """Swap all RMSNorm, RotaryEmbedding, and MLP modules between eager and compiled ops.

        `chosen` is a SimpleNamespace toolbox holding 4 separate functions (either eager or
        torch.compile-wrapped once in ops.py)
        Setting `module.ops = chosen` overrides the class default (`ops = model_ops.EAGER`) 
        on THIS model's modules only.
        no per-layer recompilation, and later forward() calls dispatch through `self.ops.<fn>(...)`.
        """
        chosen = ops.compiled() if on else ops.EAGER
        for module in self.modules():
            if isinstance(module, (RMSNorm, RotaryEmbedding, MLP)):
                module.ops = chosen