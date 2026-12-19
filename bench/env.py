"""Environment, hardware, library version, and config capture saved beside every benchmark run."""

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import triton

from inference_ladder.model.config import MODEL_ID, find_model_dir


def nvidia_smi(field: str) -> str:
    """Query one field from nvidia-smi (e.g. 'driver_version'); return '' on failure."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip().splitlines()[0]


def capture_env(settings: object = None, **extra) -> dict:
    """Capture machine, driver, library versions, model revision, load average, and settings."""
    if is_dataclass(settings):
        settings = {k: str(v) for k, v in asdict(settings).items()}
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {
        "time_sgt": datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "triton": triton.__version__,
        "driver": nvidia_smi("driver_version"),
        "gpu": gpu_name,
        "gpu_memory_mib": nvidia_smi("memory.total"),
        "model": MODEL_ID,
        "snapshot": find_model_dir().name,
        "load_avg_1_5_15min": os.getloadavg(),
        "cpus": os.cpu_count(),
        "settings": settings or {},
        **extra,
    }


def save_json(path: Path, data: dict) -> None:
    """Write `data` as indented JSON, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
