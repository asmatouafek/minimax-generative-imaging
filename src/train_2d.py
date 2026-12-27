"""Training loops for the 2D 8-mode Mixture-of-Gaussians generative game."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import mog_ring_centers, sample_mog_ring
from .losses import compute_d_loss, compute_g_loss
from .metrics import (
    empirical_lipschitz_ratio,
    estimate_local_exploitability,
    evaluate_mog_samples,
    loss_oscillation_metric,
)
from .models import MLPDiscriminator2D, MLPGenerator2D
from .utils import Timer, get_device, infinite_loader, make_fixed_noise, set_seed


def train_mog_method(method: str, n_critic: int, cfg: Dict[str, Any], seed: int | None = None) -> Dict[str, Any]:
    """Train one GAN game variant on the 2D 8-Gaussian ring distribution."""
    run_seed = cfg["seed"] if seed is None else seed
    set_seed(run_seed)
    device = get_device(prefer_cuda=False)

    n_modes = int(cfg["n_modes"])
    radius = float(cfg["radius"])
    std = float(cfg["std"])
    batch_size = int(cfg["batch_size"])
    steps = int(cfg["steps"])
    latent_dim = int(cfg["latent_dim"])
    hidden_dim = int(cfg["hidden_dim"])
    eval_every = int(cfg["eval_every"])
    n_eval = int(cfg["n_eval"])
    gp_lambda = float(cfg["gp_lambda"])
    r1_gamma = float(cfg["r1_gamma"])

    real_all, _ = sample_mog_ring(int(cfg["n_samples"]), n_modes=n_modes, radius=radius, std=std, seed=run_seed)
    centers = mog_ring_centers(n_modes=n_modes, radius=radius)
    real_eval = real_all[:n_eval]
    loader = DataLoader(
        TensorDataset(torch.from_numpy(real_all)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    it = infinite_loader(loader)

    G = MLPGenerator2D(latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
    D = MLPDiscriminator2D(hidden_dim=hidden_dim).to(device)

    betas = (0.5, 0.9) if method == "wgan_gp" else (0.5, 0.999)
    opt_g = torch.optim.Adam(G.parameters(), lr=float(cfg["lr_g"]), betas=betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=float(cfg["lr_d"]), betas=betas)

    fixed_z = make_fixed_noise(n_eval, latent_dim, seed=run_seed + 777, device=device)
    snapshots: Dict[int, np.ndarray] = {}
    history: Dict[str, list[float]] = {
        "step": [],
        "d_loss": [],
        "g_loss": [],
        "eval_step": [],
        "swd": [],
        "mmd2": [],
        "mode_coverage": [],
        "high_quality_rate": [],
        "mode_kl": [],
        "lip_mean": [],
        "exploitability": [],
    }

    with Timer() as timer:
        for step in range(1, steps + 1):
            # Critic / Discriminator best-response steps
            d_loss_val = 0.0
            for _ in range(n_critic):
                (real_batch,) = next(it)
                real_batch = real_batch.to(device)
                z = torch.randn(batch_size, latent_dim, device=device)
                with torch.no_grad():
                    fake_batch = G(z)
                opt_d.zero_grad()
                d_loss, _ = compute_d_loss(
                    method=method,
                    discriminator=D,
                    real=real_batch,
                    fake=fake_batch,
                    gp_lambda=gp_lambda,
                    r1_gamma=r1_gamma,
                )
                d_loss.backward()
                opt_d.step()
                d_loss_val = float(d_loss.item())

            # Generator update
            z = torch.randn(batch_size, latent_dim, device=device)
            opt_g.zero_grad()
            fake_g = G(z)
            g_loss = compute_g_loss(method=method, discriminator=D, fake=fake_g)
            g_loss.backward()
            opt_g.step()
            g_loss_val = float(g_loss.item())

            history["step"].append(step)
            history["d_loss"].append(d_loss_val)
            history["g_loss"].append(g_loss_val)

            if step % eval_every == 0 or step == steps or step == 1:
                G.eval()
                with torch.no_grad():
                    fake_eval = G(fixed_z).cpu().numpy()
                G.train()

                m = evaluate_mog_samples(fake_eval, real_eval, centers, std=std)
                lip = empirical_lipschitz_ratio(
                    D,
                    torch.from_numpy(real_eval[:256]).to(device),
                    torch.from_numpy(fake_eval[:256]).to(device),
                )
                expl = estimate_local_exploitability(
                    method=method,
                    generator=G,
                    discriminator=D,
                    real_batch=torch.from_numpy(real_eval[:256]),
                    latent_dim=latent_dim,
                    device=device,
                    inner_steps=5,
                    probe_lr=5e-4,
                    gp_lambda=gp_lambda,
                    r1_gamma=r1_gamma,
                )
                history["eval_step"].append(step)
                history["swd"].append(m["swd"])
                history["mmd2"].append(m["mmd2"])
                history["mode_coverage"].append(m["mode_coverage"])
                history["high_quality_rate"].append(m["high_quality_rate"])
                history["mode_kl"].append(m["mode_kl"])
                history["lip_mean"].append(lip["lip_mean"])
                history["exploitability"].append(expl["exploitability_proxy"])
                if step in (steps // 4, steps // 2, steps):
                    snapshots[step] = fake_eval.copy()

    # Final evaluation
    G.eval()
    with torch.no_grad():
        final_samples = G(fixed_z).cpu().numpy()
    final_metrics = evaluate_mog_samples(final_samples, real_eval, centers, std=std)
    final_metrics["d_loss_osc_std"] = loss_oscillation_metric(history["d_loss"])
    final_metrics["g_loss_osc_std"] = loss_oscillation_metric(history["g_loss"])
    final_metrics["final_lip_mean"] = history["lip_mean"][-1]
    final_metrics["final_exploitability"] = history["exploitability"][-1]
    final_metrics["runtime_sec"] = timer.elapsed
    final_metrics["n_critic"] = n_critic

    return {
        "method": method,
        "final_metrics": final_metrics,
        "history": history,
        "final_samples": final_samples,
        "real_eval": real_eval,
        "centers": centers,
        "snapshots": snapshots,
    }
