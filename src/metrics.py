"""Evaluation metrics and game-theoretic equilibrium diagnostics."""

from __future__ import annotations

import copy
import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg

from .losses import compute_d_loss, compute_g_loss, zero_sum_value


def _safe_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p_s = np.clip(p, eps, 1.0)
    p_s = p_s / p_s.sum()
    q_s = np.clip(q, eps, 1.0)
    q_s = q_s / q_s.sum()
    return float(np.sum(p_s * np.log(p_s / q_s)))


def sliced_wasserstein_distance(
    real: np.ndarray,
    fake: np.ndarray,
    n_projections: int = 128,
    seed: int = 42,
) -> float:
    """Estimate 1D-projected Sliced Wasserstein-1 distance between two point clouds."""
    rng = np.random.default_rng(seed)
    dim = real.shape[1]
    dirs = rng.normal(size=(n_projections, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12

    proj_r = np.sort(real @ dirs.T, axis=0)
    proj_f = np.sort(fake @ dirs.T, axis=0)
    if proj_r.shape[0] != proj_f.shape[0]:
        q = np.linspace(0.0, 1.0, min(proj_r.shape[0], proj_f.shape[0]))
        proj_r = np.quantile(proj_r, q, axis=0)
        proj_f = np.quantile(proj_f, q, axis=0)
    return float(np.mean(np.abs(proj_r - proj_f)))


def rbf_mmd(
    real: np.ndarray,
    fake: np.ndarray,
    sigma: float = 0.5,
    max_samples: int = 600,
    seed: int = 42,
) -> float:
    """Compute biased RBF-kernel MMD^2 estimate (subsampled for O(N^2) CPU speed)."""
    rng = np.random.default_rng(seed)
    if len(real) > max_samples:
        real = real[rng.choice(len(real), max_samples, replace=False)]
    if len(fake) > max_samples:
        fake = fake[rng.choice(len(fake), max_samples, replace=False)]

    gamma = 1.0 / (2.0 * sigma * sigma)
    d_rr = np.sum((real[:, None, :] - real[None, :, :]) ** 2, axis=-1)
    d_ff = np.sum((fake[:, None, :] - fake[None, :, :]) ** 2, axis=-1)
    d_rf = np.sum((real[:, None, :] - fake[None, :, :]) ** 2, axis=-1)
    k_rr = np.exp(-gamma * d_rr).mean()
    k_ff = np.exp(-gamma * d_ff).mean()
    k_rf = np.exp(-gamma * d_rf).mean()
    return float(max(0.0, k_rr + k_ff - 2.0 * k_rf))


def evaluate_mog_samples(
    fake: np.ndarray,
    real: np.ndarray,
    centers: np.ndarray,
    std: float = 0.06,
    hq_sigma: float = 3.5,
) -> Dict[str, float]:
    """Evaluate 2D Mixture-of-Gaussians sample quality and mode coverage."""
    n_modes = centers.shape[0]
    dists = np.linalg.norm(fake[:, None, :] - centers[None, :, :], axis=-1)
    nearest_dist = dists.min(axis=1)
    nearest_mode = dists.argmin(axis=1)

    hq_mask = nearest_dist <= (hq_sigma * std)
    hq_rate = float(hq_mask.mean())

    counts = np.zeros(n_modes, dtype=np.float64)
    if hq_mask.any():
        np.add.at(counts, nearest_mode[hq_mask], 1.0)
        covered_modes = int((counts >= max(1.0, 0.005 * len(fake))).sum())
        emp_probs = counts / counts.sum()
    else:
        covered_modes = 0
        emp_probs = np.zeros(n_modes, dtype=np.float64)

    uniform = np.full(n_modes, 1.0 / n_modes, dtype=np.float64)
    mode_kl = _safe_kl(emp_probs, uniform) if emp_probs.sum() > 0 else float(math.log(n_modes))
    p_nz = emp_probs[emp_probs > 0]
    entropy_ratio = float(-np.sum(p_nz * np.log(p_nz)) / math.log(n_modes)) if len(p_nz) > 0 else 0.0

    return {
        "mode_coverage": int(covered_modes),
        "mode_coverage_frac": float(covered_modes / n_modes),
        "high_quality_rate": hq_rate,
        "mode_kl": mode_kl,
        "entropy_ratio": entropy_ratio,
        "swd": sliced_wasserstein_distance(real, fake),
        "mmd2": rbf_mmd(real, fake, sigma=0.5),
    }


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray, eps: float = 1e-6) -> float:
    """Compute exact Fréchet distance between two multivariate Gaussians (FID formula)."""
    diff = mu1 - mu2
    s1 = sigma1 + np.eye(sigma1.shape[0]) * eps
    s2 = sigma2 + np.eye(sigma2.shape[0]) * eps
    covmean = linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = float(np.trace(covmean))
    dist = float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)
    return max(0.0, dist)


@torch.no_grad()
def evaluate_generated_images(
    classifier: nn.Module,
    real_images: torch.Tensor,
    fake_images: torch.Tensor,
    n_classes: int,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Compute FFD (Fréchet Feature Distance), IS, mode coverage, KL, and NN distance."""
    classifier.eval()

    def _run_clf(imgs: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        feats_list, probs_list = [], []
        for i in range(0, len(imgs), batch_size):
            batch = imgs[i : i + batch_size].to(device)
            f = classifier.extract_features(batch)
            logits = classifier.classifier(f)
            p = F.softmax(logits, dim=-1)
            feats_list.append(f.cpu().numpy())
            probs_list.append(p.cpu().numpy())
        return np.concatenate(feats_list, axis=0), np.concatenate(probs_list, axis=0)

    r_feats, _ = _run_clf(real_images)
    f_feats, f_probs = _run_clf(fake_images)

    # Fréchet Feature Distance (FFD)
    mu_r, sig_r = r_feats.mean(axis=0), np.cov(r_feats, rowvar=False)
    mu_f, sig_f = f_feats.mean(axis=0), np.cov(f_feats, rowvar=False)
    ffd = frechet_distance(mu_r, sig_r, mu_f, sig_f)

    # Inception-style Score (IS)
    py = np.clip(f_probs.mean(axis=0, keepdims=True), 1e-12, 1.0)
    pyx = np.clip(f_probs, 1e-12, 1.0)
    kl_is = np.sum(pyx * (np.log(pyx) - np.log(py)), axis=1)
    inception_score = float(np.exp(np.mean(kl_is)))

    # Mode distribution diagnostics
    preds = f_probs.argmax(axis=1)
    counts = np.bincount(preds, minlength=n_classes).astype(np.float64)
    emp_probs = counts / max(counts.sum(), 1.0)
    covered = int((counts >= max(1.0, 0.01 * len(fake_images))).sum())
    uniform = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    mode_kl = _safe_kl(emp_probs, uniform)
    p_nz = emp_probs[emp_probs > 0]
    entropy_ratio = float(-np.sum(p_nz * np.log(p_nz)) / math.log(n_classes)) if len(p_nz) > 0 else 0.0
    mean_conf = float(f_probs.max(axis=1).mean())

    # Pixel-level nearest-neighbor L2 distance check (anti-memorization sanity check)
    rng = np.random.default_rng(42)
    n_check = min(256, len(fake_images))
    n_ref = min(1000, len(real_images))
    f_flat = fake_images[rng.choice(len(fake_images), n_check, replace=False)].flatten(1).cpu().numpy()
    r_flat = real_images[rng.choice(len(real_images), n_ref, replace=False)].flatten(1).cpu().numpy()
    # Efficient pairwise L2
    f_sq = np.sum(f_flat ** 2, axis=1, keepdims=True)
    r_sq = np.sum(r_flat ** 2, axis=1, keepdims=True).T
    dists = np.sqrt(np.maximum(0.0, f_sq + r_sq - 2.0 * (f_flat @ r_flat.T)))
    nn_dist_mean = float(dists.min(axis=1).mean())

    # Intra-fake pixel diversity proxy
    f_sub = fake_images[: min(200, len(fake_images))].flatten(1).cpu().numpy()
    pair_d = np.sqrt(np.maximum(0.0, np.sum(f_sub ** 2, axis=1, keepdims=True) + np.sum(f_sub ** 2, axis=1, keepdims=True).T - 2.0 * (f_sub @ f_sub.T)))
    triu = pair_d[np.triu_indices(len(f_sub), k=1)]
    diversity = float(triu.mean())

    return {
        "ffd": ffd,
        "inception_score": inception_score,
        "mode_coverage": covered,
        "mode_coverage_frac": float(covered / n_classes),
        "mode_kl": mode_kl,
        "entropy_ratio": entropy_ratio,
        "mean_confidence": mean_conf,
        "nn_pixel_l2": nn_dist_mean,
        "pixel_diversity": diversity,
        "mode_probs": [float(v) for v in emp_probs],
    }


def empirical_lipschitz_ratio(
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> Dict[str, float]:
    """Estimate empirical input-space Lipschitz constant max/mean ||grad_x D(x_hat)||_2."""
    batch_size = min(real.size(0), fake.size(0))
    r = real[:batch_size].detach()
    f = fake[:batch_size].detach()
    alpha_shape = [batch_size] + [1] * (r.ndim - 1)
    alpha = torch.rand(alpha_shape, device=r.device, dtype=r.dtype)
    interp = (alpha * r + (1.0 - alpha) * f).requires_grad_(True)
    out = discriminator(interp)
    grads = torch.autograd.grad(out.sum(), interp, create_graph=False, retain_graph=False)[0]
    norms = grads.flatten(1).norm(2, dim=1)
    return {
        "lip_mean": float(norms.mean().item()),
        "lip_max": float(norms.max().item()),
    }


def estimate_local_exploitability(
    method: str,
    generator: nn.Module,
    discriminator: nn.Module,
    real_batch: torch.Tensor,
    latent_dim: int,
    device: torch.device,
    inner_steps: int = 5,
    probe_lr: float = 1e-3,
    gp_lambda: float = 10.0,
    r1_gamma: float = 2.0,
) -> Dict[str, float]:
    """Measure local Nash exploitability (duality gap proxy) via short best-response probes.

    Freezes G and allows a clone of D to ascend the payoff for `inner_steps`, giving Delta_D >= 0.
    Freezes D and allows a clone of G to descend the payoff for `inner_steps`, giving Delta_G >= 0.
    At an exact local Nash equilibrium, Delta_D = Delta_G = 0.
    """
    real = real_batch.to(device)
    z_gen = torch.Generator(device="cpu").manual_seed(9999)
    z = torch.randn(real.size(0), latent_dim, generator=z_gen).to(device)

    with torch.no_grad():
        fake0 = generator(z)
        v0 = float(zero_sum_value(method, discriminator, real, fake0).item())

    # Discriminator best-response probe (clone to keep live training untouched)
    d_probe = copy.deepcopy(discriminator).to(device)
    opt_d = torch.optim.Adam(d_probe.parameters(), lr=probe_lr, betas=(0.5, 0.999))
    for _ in range(inner_steps):
        opt_d.zero_grad()
        loss_d, _ = compute_d_loss(method, d_probe, real, fake0, gp_lambda=gp_lambda, r1_gamma=r1_gamma)
        loss_d.backward()
        opt_d.step()
    with torch.no_grad():
        v_d = float(zero_sum_value(method, d_probe, real, fake0).item())
    delta_d = max(0.0, v_d - v0)

    # Generator best-response probe
    g_probe = copy.deepcopy(generator).to(device)
    opt_g = torch.optim.Adam(g_probe.parameters(), lr=probe_lr, betas=(0.5, 0.999))
    for _ in range(inner_steps):
        opt_g.zero_grad()
        fake_p = g_probe(z)
        loss_g = compute_g_loss(method, discriminator, fake_p)
        loss_g.backward()
        opt_g.step()
    with torch.no_grad():
        fake_best = g_probe(z)
        v_g = float(zero_sum_value(method, discriminator, real, fake_best).item())
    delta_g = max(0.0, v0 - v_g)

    return {
        "base_value": v0,
        "delta_d": delta_d,
        "delta_g": delta_g,
        "exploitability_proxy": delta_d + delta_g,
    }


def flatten_grads(params: list[torch.nn.Parameter]) -> torch.Tensor:
    """Flatten parameter gradients into a single 1D vector."""
    chunks = []
    for p in params:
        if p.grad is None:
            chunks.append(torch.zeros_like(p).flatten())
        else:
            chunks.append(p.grad.detach().flatten())
    return torch.cat(chunks)


def loss_oscillation_metric(series: list[float], tail_frac: float = 0.25) -> float:
    """Compute standard deviation over the final window of a loss curve."""
    if not series:
        return 0.0
    k = max(2, int(len(series) * tail_frac))
    return float(np.std(series[-k:]))
