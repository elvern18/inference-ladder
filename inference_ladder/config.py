from dataclasses import dataclass 

import torch
import json 
from .model.config import MODEL_ID
from pathlib import Path 

@dataclass(frozen=True)
class EngineConfig:
    '''
    defaults turn every optimisation on (full production paged engine) 
    '''
    model_id: str = MODEL_ID 
    dtype: torch.dtype = torch.bfloat16
    max_batch_size: int = 128 # max concurrent running reqs
    max_len: int = 4096 # max prompt + generated tokens per req 
    kv_memory_gib: float = 6.5 # target KV pool budget across all ladder rungs 
    kv_memory_fraction: float = 0.8 # safety cap as a share of free GPU memory 
    page_size: int = 16 # tokens per KV page 
    n_pages: int | None = None # override pool size directly 
    static_batch: bool = False # static / continuous batching flag 
    token_budget: int = 512 # max tokens per step
    attn_backend: str = "triton" # "triton" (in place paged kernel) or "gather" (pytorch gather) 
    prefix_caching: bool= True # hash-chain prefix sharing + LRU page retention 
    cuda_graphs: bool = True # replay buckted CUDA graphs on decode-only steps 
    graph_buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
    overlap: bool = True  # launch step N+1 before step N's tokens reach CPU
    compile: bool = True  # torch.compile per-layer math with fused residual + RMSNorm

    def __post_init__(self) -> None:
        """Validate incompatible flag combinations up front."""
        if self.attn_backend not in ("triton", "gather"):
            raise ValueError(f"attn_backend must be 'triton' or 'gather', got {self.attn_backend!r}")
        if self.cuda_graphs and self.attn_backend != "triton":
            raise ValueError("cuda_graphs=True requires attn_backend='triton' "
                             "(gather allocates variable-length slices incompatible with graph capture)")

def config_from(pairs: list[str]) -> EngineConfig:
    """
    Build EngineConfig from CLI KEY=VALUE overrides (e.g. ['compile=false', 'token_budget=1000000']).
    """
    overrides = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        overrides[key] = parse_value(value)
    return EngineConfig(**overrides)


def parse_value(text: str):
    """
    Parse CLI string into int, float, bool, None, or str.
    """
    if text.lower() == "none":
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text.lower(), text)
