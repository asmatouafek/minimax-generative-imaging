"""Utility helpers for reproducibility, configuration I/O, and logging."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Use deterministic algorithms where supported on CPU without erroring on minor ops
    torch.use_deterministic_algorithms(False)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the best available PyTorch device."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(data: Any, path: str | Path) -> Path:
    """Write data to a JSON file, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return out


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not already exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


class Timer:
    """Simple wall-clock timer context manager."""

    def __init__(self) -> None:
        self.start_time: float = 0.0
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args: object) -> None:
        self.elapsed = time.perf_counter() - self.start_time


def infinite_loader(dataloader: torch.utils.data.DataLoader):
    """Yield batches indefinitely from a finite DataLoader."""
    while True:
        for batch in dataloader:
            yield batch


def make_fixed_noise(n: int, latent_dim: int, seed: int, device: torch.device) -> torch.Tensor:
    """Generate a reproducible latent tensor using an isolated generator."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(n, latent_dim, generator=gen)
    return z.to(device)
