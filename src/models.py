"""Neural architectures for 2D generative games and 28x28 imaging tasks.

Design notes:
- Discriminators/Critics deliberately omit BatchNorm so per-sample gradient
  penalties (WGAN-GP and R1) remain mathematically well-defined.
- ShapeModeClassifier provides a penultimate embedding layer for Fréchet Feature
  Distance (FFD) and class probabilities for Inception-style Score (IS) and
  mode coverage evaluation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPGenerator2D(nn.Module):
    """Lightweight residual-free MLP generator mapping z -> R^2."""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MLPDiscriminator2D(nn.Module):
    """Lightweight MLP discriminator/critic mapping R^2 -> scalar logit."""

    def __init__(self, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ImageGenerator(nn.Module):
    """Compact DCGAN-style generator producing 28x28 grayscale images in [-1, 1]."""

    def __init__(self, latent_dim: int = 32, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, c * 2 * 7 * 7),
            nn.BatchNorm1d(c * 2 * 7 * 7),
            nn.ReLU(True),
        )
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(True),
            nn.ConvTranspose2d(c, c // 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c // 2),
            nn.ReLU(True),
            nn.Conv2d(c // 2, 1, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
        self.base_channels = c

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, self.base_channels * 2, 7, 7)
        return self.conv(h)


class ImageDiscriminator(nn.Module):
    """Strided-CNN discriminator/critic for 28x28 images (no BatchNorm)."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=4, stride=2, padding=1),      # 14x14
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1),  # 7x7
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Linear(c * 4 * 4 * 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return self.head(h).squeeze(-1)


class ShapeModeClassifier(nn.Module):
    """Deterministic CNN evaluator returning logits and penultimate features."""

    def __init__(self, n_classes: int = 8, feat_dim: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),  # 7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(
            nn.Linear(64, feat_dim),
            nn.ReLU(True),
        )
        self.classifier = nn.Linear(feat_dim, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x).flatten(1)
        return self.proj(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))
