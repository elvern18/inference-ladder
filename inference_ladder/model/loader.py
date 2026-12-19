'''
Build qwen3 on gpu and fill it with checkpoint's weight 

checkpoint is basically saved snapshot of the model's weights
'''
from pathlib import Path

import torch
from safetensors import safe_open

from .config import load_config
from .qwen3 import Qwen3ForCausalLM


def load_model(model_dir: Path, dtype: torch.dtype = torch.bfloat16,
               device: str = "cuda") -> Qwen3ForCausalLM:
    cfg = load_config(model_dir)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = Qwen3ForCausalLM(cfg)
    finally:
        torch.set_default_dtype(previous)
    load_weights(model, model_dir)
    return model.eval().requires_grad_(False)


def load_weights(model: Qwen3ForCausalLM, model_dir: Path) -> list[str]:
    """
    Copy every tensor in model.safetensors into the parameter of the same name.
    """
    if model.cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight
    params = dict(model.named_parameters())  
    loaded = []
    with safe_open(Path(model_dir) / "model.safetensors", framework="pt", device="cpu") as f:
        for name in f.keys():
            if name not in params:  
                continue
            with torch.no_grad():
                params[name].copy_(f.get_tensor(name)) 
            loaded.append(name)
    missing = set(params) - set(loaded)
    if missing:
        raise ValueError(f"no weights in the checkpoint for: {sorted(missing)}")
    return loaded
