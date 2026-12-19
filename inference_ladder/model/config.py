import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
MODEL_ID = "Qwen/Qwen3-0.6B"

@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

def find_model_dir(model_id: str = MODEL_ID) -> Path:
    '''
    model directory of qwen3 0.6B, cache in ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/<revision>.
    
    doesnt download the model, only reads the config.json and generation_config.json.
    '''
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    repo = hub / ("models--" + model_id.replace("/", "--"))
    revision = (repo / "refs" / "main").read_text().strip()
    return repo / "snapshots" / revision

def load_config(model_dir: Path) -> ModelConfig:
    raw = json.loads((model_dir / "config.json").read_text())
    return ModelConfig(**{f.name: raw[f.name] for f in fields(ModelConfig)})

def load_eos_ids(model_dir: Path) -> tuple[int, ...]:
    """Read all end-of-sequence token ids from generation_config.json: (151645, 151643) for Qwen3."""
    eos = json.loads((Path(model_dir) / "generation_config.json").read_text())["eos_token_id"]
    return tuple(eos) if isinstance(eos, list) else (eos,)