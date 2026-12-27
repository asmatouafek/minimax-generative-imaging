"""Game-theoretic GAN loss functions and gradient-based regularizers.

Implemented games:
    1. vanilla_gan : Original zero-sum minimax JS-GAN (saturating G loss).
    2. ns_gan      : Non-saturating GAN (asymmetric G loss).
    3. r1_gan      : NS-GAN + R1 zero-centered gradient penalty on real data
                     (Mescheder et al., 2018 - local Nash convergence).
    4. wgan_gp     : Wasserstein-1 Kantorovich-Rubinstein dual with soft
                     1-Lipschitz gradient penalty (Gulrajani et al., 2017).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_METHODS = ("vanilla_gan", "ns_gan", "r1_gan", "wgan_gp")


def r1_gradient_penalty(discriminator: nn.Module, real: torch.Tensor) -> torch.Tensor:
    """Compute E[||grad_x D(x)||_2^2] on real samples."""
    real_req = real.detach().requires_grad_(True)
    scores = discriminator(real_req)
    grads = torch.autograd.grad(
        outputs=scores.sum(),
        inputs=real_req,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norms_sq = grads.flatten(1).pow(2).sum(dim=1)
    return grad_norms_sq.mean()


def wgan_gradient_penalty(
    critic: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    """Compute soft 1-Lipschitz penalty E[(||grad_x D(x_hat)||_2 - 1)^2] and mean norm."""
    batch_size = real.size(0)
    alpha_shape = [batch_size] + [1] * (real.ndim - 1)
    alpha = torch.rand(alpha_shape, device=real.device, dtype=real.dtype)
    interp = (alpha * real.detach() + (1.0 - alpha) * fake.detach()).requires_grad_(True)
    scores = critic(interp)
    grads = torch.autograd.grad(
        outputs=scores.sum(),
        inputs=interp,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norms = grads.flatten(1).norm(2, dim=1)
    penalty = ((grad_norms - 1.0) ** 2).mean()
    return penalty, float(grad_norms.detach().mean().item())


def compute_d_loss(
    method: str,
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
    gp_lambda: float = 10.0,
    r1_gamma: float = 2.0,
) -> Tuple[torch.Tensor, dict[str, float]]:
    """Return discriminator/critic loss to minimize and diagnostic scalars."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {SUPPORTED_METHODS}.")

    fake_det = fake.detach()
    d_real = discriminator(real)
    d_fake = discriminator(fake_det)

    stats: dict[str, float] = {
        "d_real_mean": float(d_real.detach().mean().item()),
        "d_fake_mean": float(d_fake.detach().mean().item()),
    }

    if method in ("vanilla_gan", "ns_gan"):
        # Minimize -E[log sigma(D(x))] - E[log(1 - sigma(D(G(z))))]
        loss_real = F.softplus(-d_real).mean()
        loss_fake = F.softplus(d_fake).mean()
        loss = loss_real + loss_fake
        stats["gp_term"] = 0.0
        stats["js_value_est"] = float((torch.log(torch.tensor(4.0)) - loss.detach()).item())
        return loss, stats

    if method == "r1_gan":
        loss_real = F.softplus(-d_real).mean()
        loss_fake = F.softplus(d_fake).mean()
        r1 = r1_gradient_penalty(discriminator, real)
        loss = loss_real + loss_fake + 0.5 * r1_gamma * r1
        stats["gp_term"] = float((0.5 * r1_gamma * r1).detach().item())
        stats["r1_norm_sq"] = float(r1.detach().item())
        stats["js_value_est"] = float((torch.log(torch.tensor(4.0)) - (loss_real + loss_fake).detach()).item())
        return loss, stats

    # wgan_gp: maximize E[D(real)] - E[D(fake)] - lambda * GP
    w_dist_est = d_real.mean() - d_fake.mean()
    gp, mean_gnorm = wgan_gradient_penalty(discriminator, real, fake_det)
    loss = -w_dist_est + gp_lambda * gp
    stats["gp_term"] = float((gp_lambda * gp).detach().item())
    stats["mean_grad_norm"] = mean_gnorm
    stats["wasserstein_est"] = float(w_dist_est.detach().item())
    return loss, stats


def compute_g_loss(
    method: str,
    discriminator: nn.Module,
    fake: torch.Tensor,
) -> torch.Tensor:
    """Return generator loss to minimize for the specified game formulation."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {SUPPORTED_METHODS}.")

    d_fake = discriminator(fake)
    if method == "vanilla_gan":
        # Exact saturating zero-sum objective: E[log(1 - sigma(D(G(z))))] = -E[softplus(D(G(z)))]
        return -F.softplus(d_fake).mean()
    if method in ("ns_gan", "r1_gan"):
        # Non-saturating heuristic: -E[log sigma(D(G(z)))] = E[softplus(-D(G(z)))]
        return F.softplus(-d_fake).mean()
    # wgan_gp: minimize -E[D(G(z))]
    return -d_fake.mean()


def zero_sum_value(
    method: str,
    discriminator: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the raw two-player payoff V(D, G) (D maximizes, G minimizes)."""
    d_real = discriminator(real)
    d_fake = discriminator(fake)
    if method == "wgan_gp":
        return d_real.mean() - d_fake.mean()
    # JS-GAN minimax payoff: E[log sigma(D(x))] + E[log(1 - sigma(D(G(z))))]
    return -(F.softplus(-d_real).mean() + F.softplus(d_fake).mean())
