"""Helpers shared by training, evaluation, and the demo."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

import config
from model import WakeWordCNN


def set_seed(seed: int = config.SEED) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and GPU) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(
    model: nn.Module, path: Path, threshold: float, model_kwargs: dict | None = None
) -> None:
    """Save weights, the decision threshold chosen on val, and the WakeWordCNN constructor arguments."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_kwargs": model_kwargs or {},
            "threshold": float(threshold),
        },
        path,
    )


def load_model(path: Path, device: str | torch.device = "cpu") -> tuple[nn.Module, float]:
    """Load a checkpoint written by save_checkpoint; return (model in eval mode, threshold)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = WakeWordCNN(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["threshold"]


def fetch_pretrained(
    path: Path = config.CHECKPOINT_PATH, url: str | None = config.PRETRAINED_URL
) -> Path:
    """Return the checkpoint path, downloading it from `url` first if it isn't there."""
    path = Path(path)
    if path.exists():
        return path
    if url is None:
        raise FileNotFoundError(
            f"No checkpoint at {path}. Train one with 'python src/main.py train', "
            "or set PRETRAINED_URL in src/config.py."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pretrained model from {url}")
    torch.hub.download_url_to_file(url, str(path))
    return path
