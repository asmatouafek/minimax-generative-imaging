"""Datasets for 2D equilibrium analysis and 28x28 multi-modal generative imaging.

Supports:
1. 2D 8-mode Mixture of Gaussians on a circle (known ground-truth density & modes).
2. `synth_shapes`: Offline, deterministic 8-class 28x28 anti-aliased geometric glyphs
   with controlled geometric perturbations (translation, scale, rotation, stroke noise).
3. Optional `mnist`: Standard torchvision MNIST loader (requires local cache or network).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, TensorDataset

SHAPE_NAMES: list[str] = [
    "circle",
    "square",
    "triangle",
    "diamond",
    "plus",
    "cross_x",
    "ring",
    "bars",
]


def mog_ring_centers(n_modes: int = 8, radius: float = 2.0) -> np.ndarray:
    """Return exact mode centers arranged uniformly on a circle."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_modes, endpoint=False)
    return np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1).astype(np.float32)


def sample_mog_ring(
    n_samples: int,
    n_modes: int = 8,
    radius: float = 2.0,
    std: float = 0.06,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample points and mode labels from a symmetric 2D Gaussian ring."""
    rng = np.random.default_rng(seed)
    centers = mog_ring_centers(n_modes=n_modes, radius=radius)
    labels = rng.integers(0, n_modes, size=n_samples)
    noise = rng.normal(loc=0.0, scale=std, size=(n_samples, 2)).astype(np.float32)
    points = centers[labels] + noise
    return points.astype(np.float32), labels.astype(np.int64)


def _rotate_points(pts: list[tuple[float, float]], cx: float, cy: float, angle: float) -> list[tuple[float, float]]:
    ca, sa = math.cos(angle), math.sin(angle)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + ca * dx - sa * dy, cy + sa * dx + ca * dy))
    return out


def _render_shape(
    shape_id: int,
    rng: np.random.Generator,
    image_size: int = 28,
    supersample: int = 3,
    noise_std: float = 0.03,
) -> np.ndarray:
    """Render a single anti-aliased geometric glyph in [-1, 1]."""
    canvas_size = image_size * supersample
    img = Image.new("L", (canvas_size, canvas_size), 0)
    draw = ImageDraw.Draw(img)

    # Controlled geometric diversity so intra-mode variance is non-trivial
    cx = canvas_size * (0.5 + rng.uniform(-0.07, 0.07))
    cy = canvas_size * (0.5 + rng.uniform(-0.07, 0.07))
    r = canvas_size * rng.uniform(0.28, 0.35)
    angle = rng.uniform(-0.18, 0.18)
    stroke = max(2, int(round(canvas_size * rng.uniform(0.11, 0.14))))
    fg = int(rng.integers(230, 256))

    name = SHAPE_NAMES[shape_id]
    if name == "circle":
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fg)
    elif name == "square":
        s = r * 0.88
        pts = [(cx - s, cy - s), (cx + s, cy - s), (cx + s, cy + s), (cx - s, cy + s)]
        draw.polygon(_rotate_points(pts, cx, cy, angle), fill=fg)
    elif name == "triangle":
        pts = [
            (cx, cy - r * 1.05),
            (cx + r * 1.0, cy + r * 0.82),
            (cx - r * 1.0, cy + r * 0.82),
        ]
        draw.polygon(_rotate_points(pts, cx, cy, angle), fill=fg)
    elif name == "diamond":
        pts = [
            (cx, cy - r * 1.12),
            (cx + r * 0.85, cy),
            (cx, cy + r * 1.12),
            (cx - r * 0.85, cy),
        ]
        draw.polygon(_rotate_points(pts, cx, cy, angle), fill=fg)
    elif name == "plus":
        arm = r * 1.05
        half_w = stroke * 0.58
        v_rect = [(cx - half_w, cy - arm), (cx + half_w, cy - arm), (cx + half_w, cy + arm), (cx - half_w, cy + arm)]
        h_rect = [(cx - arm, cy - half_w), (cx + arm, cy - half_w), (cx + arm, cy + half_w), (cx - arm, cy + half_w)]
        draw.polygon(_rotate_points(v_rect, cx, cy, angle), fill=fg)
        draw.polygon(_rotate_points(h_rect, cx, cy, angle), fill=fg)
    elif name == "cross_x":
        arm = r * 1.02
        half_w = stroke * 0.55
        rot = angle + math.pi / 4.0
        v_rect = [(cx - half_w, cy - arm), (cx + half_w, cy - arm), (cx + half_w, cy + arm), (cx - half_w, cy + arm)]
        h_rect = [(cx - arm, cy - half_w), (cx + arm, cy - half_w), (cx + arm, cy + half_w), (cx - arm, cy + half_w)]
        draw.polygon(_rotate_points(v_rect, cx, cy, rot), fill=fg)
        draw.polygon(_rotate_points(h_rect, cx, cy, rot), fill=fg)
    elif name == "ring":
        outer = r * 1.02
        inner = r * 0.52
        draw.ellipse((cx - outer, cy - outer, cx + outer, cy + outer), fill=fg)
        draw.ellipse((cx - inner, cy - inner, cx + inner, cy + inner), fill=0)
    elif name == "bars":
        w = r * 1.05
        h = stroke * 0.55
        offset = r * 0.55
        for dy in (-offset, offset):
            rect = [
                (cx - w, cy + dy - h),
                (cx + w, cy + dy - h),
                (cx + w, cy + dy + h),
                (cx - w, cy + dy + h),
            ]
            draw.polygon(_rotate_points(rect, cx, cy, angle), fill=fg)
    else:
        raise ValueError(f"Unknown shape_id: {shape_id}")

    resample = getattr(Image, "Resampling", Image).LANCZOS
    down = img.resize((image_size, image_size), resample=resample)
    arr = np.asarray(down, dtype=np.float32) / 255.0
    if noise_std > 0:
        arr = np.clip(arr + rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32), 0.0, 1.0)
    # Normalize from [0, 1] to [-1, 1] for Tanh generator output
    return (arr * 2.0 - 1.0).astype(np.float32)


def generate_synth_shapes(
    n_samples: int,
    n_classes: int = 8,
    image_size: int = 28,
    seed: int = 42,
    noise_std: float = 0.03,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate a balanced synthetic 28x28 grayscale imaging dataset."""
    if not (1 <= n_classes <= len(SHAPE_NAMES)):
        raise ValueError(f"n_classes must be between 1 and {len(SHAPE_NAMES)}")
    rng = np.random.default_rng(seed)
    labels = np.arange(n_samples, dtype=np.int64) % n_classes
    rng.shuffle(labels)

    images = np.empty((n_samples, 1, image_size, image_size), dtype=np.float32)
    for i, lbl in enumerate(labels):
        images[i, 0] = _render_shape(int(lbl), rng=rng, image_size=image_size, noise_std=noise_std)
    return torch.from_numpy(images), torch.from_numpy(labels)


def load_imaging_data(
    dataset: str = "synth_shapes",
    n_train: int = 8000,
    n_test: int = 1600,
    batch_size: int = 128,
    seed: int = 42,
    data_root: str | Path = "data",
    n_classes: int = 8,
    image_size: int = 28,
) -> Tuple[DataLoader, DataLoader, int, list[str]]:
    """Build reproducible train and test DataLoaders for `synth_shapes` or `mnist`."""
    if dataset == "synth_shapes":
        x_tr, y_tr = generate_synth_shapes(n_train, n_classes=n_classes, image_size=image_size, seed=seed)
        x_te, y_te = generate_synth_shapes(n_test, n_classes=n_classes, image_size=image_size, seed=seed + 10_000)
        class_names = SHAPE_NAMES[:n_classes]
        num_classes = n_classes
    elif dataset == "mnist":
        from torchvision import datasets, transforms

        tfm = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        tr_ds = datasets.MNIST(root=str(data_root), train=True, download=True, transform=tfm)
        te_ds = datasets.MNIST(root=str(data_root), train=False, download=True, transform=tfm)
        g = torch.Generator().manual_seed(seed)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g)
        te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, drop_last=False)
        return tr_loader, te_loader, 10, [str(i) for i in range(10)]
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}. Choose 'synth_shapes' or 'mnist'.")

    tr_ds = TensorDataset(x_tr, y_tr)
    te_ds = TensorDataset(x_te, y_te)
    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    return tr_loader, te_loader, num_classes, class_names
