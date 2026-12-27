"""Training loops for 28x28 multi-modal imaging games and the Mode Classifier."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .losses import compute_d_loss, compute_g_loss
from .metrics import (
    empirical_lipschitz_ratio,
    estimate_local_exploitability,
    evaluate_generated_images,
    loss_oscillation_metric,
)
from .models import ImageDiscriminator, ImageGenerator, ShapeModeClassifier
from .utils import Timer, get_device, infinite_loader, make_fixed_noise, set_seed


def train_mode_classifier(
    train_loader: DataLoader,
    test_loader: DataLoader,
    n_classes: int,
    epochs: int = 10,
    seed: int = 42,
    device: torch.device | None = None,
) -> Tuple[ShapeModeClassifier, float]:
    """Train a lightweight CNN classifier used for FFD, IS, and mode coverage."""
    set_seed(seed)
    device = get_device(prefer_cuda=False) if device is None else device
    clf = ShapeModeClassifier(n_classes=n_classes, feat_dim=64).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1.5e-3)

    for _ in range(epochs):
        clf.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(clf(x), y)
            loss.backward()
            opt.step()

    clf.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = clf(x).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.size(0))
    acc = correct / max(total, 1)
    return clf, float(acc)


def collect_images(loader: DataLoader, max_samples: int) -> torch.Tensor:
    """Concatenate up to `max_samples` images from a DataLoader onto CPU."""
    chunks = []
    count = 0
    for x, _ in loader:
        chunks.append(x.cpu())
        count += x.size(0)
        if count >= max_samples:
            break
    return torch.cat(chunks, dim=0)[:max_samples]


def train_image_gan(
    method: str,
    n_critic: int,
    train_loader: DataLoader,
    real_eval: torch.Tensor,
    classifier: ShapeModeClassifier,
    n_classes: int,
    cfg: Dict[str, Any],
    seed: int,
    steps: int | None = None,
) -> Dict[str, Any]:
    """Train a single 28x28 GAN game variant and log quantitative + stability metrics."""
    set_seed(seed)
    device = get_device(prefer_cuda=False)

    total_steps = int(cfg["steps"]) if steps is None else int(steps)
    batch_size = int(cfg["batch_size"])
    latent_dim = int(cfg["latent_dim"])
    lr_g = float(cfg["lr_g"])
    lr_d = float(cfg["lr_d"])
    gp_lambda = float(cfg["gp_lambda"])
    r1_gamma = float(cfg["r1_gamma"])
    eval_every = int(cfg["eval_every"])
    n_eval = min(int(cfg["n_eval"]), len(real_eval))
    g_ch = int(cfg.get("g_base_channels", 32))
    d_ch = int(cfg.get("d_base_channels", 16))

    G = ImageGenerator(latent_dim=latent_dim, base_channels=g_ch).to(device)
    D = ImageDiscriminator(base_channels=d_ch).to(device)

    betas = (0.5, 0.9) if method == "wgan_gp" else (0.5, 0.999)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g, betas=betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d, betas=betas)

    it = infinite_loader(train_loader)
    fixed_z = make_fixed_noise(n_eval, latent_dim, seed=seed + 555, device=device)
    vis_z = fixed_z[:64]

    history: Dict[str, list[float]] = {
        "step": [],
        "d_loss": [],
        "g_loss": [],
        "g_grad_norm": [],
        "d_grad_norm": [],
        "eval_step": [],
        "ffd": [],
        "inception_score": [],
        "mode_coverage": [],
        "mode_kl": [],
        "entropy_ratio": [],
        "lip_mean": [],
        "lip_max": [],
        "exploitability": [],
    }

    with Timer() as timer:
        for step in range(1, total_steps + 1):
            d_loss_val = 0.0
            d_gnorm = 0.0
            for _ in range(n_critic):
                real_x, _ = next(it)
                real_x = real_x.to(device)
                z = torch.randn(real_x.size(0), latent_dim, device=device)
                with torch.no_grad():
                    fake_x = G(z)
                opt_d.zero_grad()
                d_loss, _ = compute_d_loss(
                    method=method,
                    discriminator=D,
                    real=real_x,
                    fake=fake_x,
                    gp_lambda=gp_lambda,
                    r1_gamma=r1_gamma,
                )
                d_loss.backward()
                d_gnorm = float(
                    torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=1e6).item()
                )
                opt_d.step()
                d_loss_val = float(d_loss.item())

            z = torch.randn(batch_size, latent_dim, device=device)
            opt_g.zero_grad()
            fake_g = G(z)
            g_loss = compute_g_loss(method=method, discriminator=D, fake=fake_g)
            g_loss.backward()
            g_gnorm = float(
                torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=1e6).item()
            )
            opt_g.step()
            g_loss_val = float(g_loss.item())

            history["step"].append(step)
            history["d_loss"].append(d_loss_val)
            history["g_loss"].append(g_loss_val)
            history["d_grad_norm"].append(d_gnorm)
            history["g_grad_norm"].append(g_gnorm)

            if step == 1 or step % eval_every == 0 or step == total_steps:
                G.eval()
                fake_chunks = []
                with torch.no_grad():
                    for i in range(0, n_eval, 256):
                        fake_chunks.append(G(fixed_z[i : i + 256]).cpu())
                fake_eval = torch.cat(fake_chunks, dim=0)
                G.train()

                qm = evaluate_generated_images(
                    classifier=classifier,
                    real_images=real_eval[:n_eval],
                    fake_images=fake_eval,
                    n_classes=n_classes,
                    device=device,
                )
                lip = empirical_lipschitz_ratio(
                    D,
                    real_eval[:128].to(device),
                    fake_eval[:128].to(device),
                )
                expl = estimate_local_exploitability(
                    method=method,
                    generator=G,
                    discriminator=D,
                    real_batch=real_eval[:64],
                    latent_dim=latent_dim,
                    device=device,
                    inner_steps=4,
                    probe_lr=3e-4,
                    gp_lambda=gp_lambda,
                    r1_gamma=r1_gamma,
                )
                history["eval_step"].append(step)
                history["ffd"].append(qm["ffd"])
                history["inception_score"].append(qm["inception_score"])
                history["mode_coverage"].append(qm["mode_coverage"])
                history["mode_kl"].append(qm["mode_kl"])
                history["entropy_ratio"].append(qm["entropy_ratio"])
                history["lip_mean"].append(lip["lip_mean"])
                history["lip_max"].append(lip["lip_max"])
                history["exploitability"].append(expl["exploitability_proxy"])

    # Final evaluation + visual sample grid
    G.eval()
    with torch.no_grad():
        sample_grid = G(vis_z).cpu().numpy()
        fake_chunks = []
        for i in range(0, n_eval, 256):
            fake_chunks.append(G(fixed_z[i : i + 256]).cpu())
        final_fake = torch.cat(fake_chunks, dim=0)

    final_metrics = evaluate_generated_images(
        classifier=classifier,
        real_images=real_eval[:n_eval],
        fake_images=final_fake,
        n_classes=n_classes,
        device=device,
    )
    final_metrics["d_loss_osc_std"] = loss_oscillation_metric(history["d_loss"])
    final_metrics["g_loss_osc_std"] = loss_oscillation_metric(history["g_loss"])
    final_metrics["final_lip_mean"] = history["lip_mean"][-1]
    final_metrics["final_lip_max"] = history["lip_max"][-1]
    final_metrics["final_exploitability"] = history["exploitability"][-1]
    final_metrics["runtime_sec"] = timer.elapsed
    final_metrics["n_critic"] = n_critic
    final_metrics["seed"] = seed

    return {
        "method": method,
        "seed": seed,
        "n_critic": n_critic,
        "final_metrics": final_metrics,
        "history": history,
        "sample_grid": sample_grid,
    }
