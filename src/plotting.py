"""Publication-quality matplotlib visualizations for game-theoretic experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Cohesive colorblind-safe palette
PALETTE: Dict[str, str] = {
    "SimGDA": "#D55E00",
    "AltGDA": "#E69F00",
    "Extragradient": "#0072B2",
    "OGDA": "#009E73",
    "ConsensusOpt": "#CC79A7",
    "vanilla_gan": "#D55E00",
    "ns_gan": "#E69F00",
    "r1_gan": "#0072B2",
    "wgan_gp": "#009E73",
}

LABELS: Dict[str, str] = {
    "vanilla_gan": "Vanilla JS-GAN",
    "ns_gan": "NS-GAN",
    "r1_gan": "R1-GAN",
    "wgan_gp": "WGAN-GP",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_bilinear_dynamics(
    trajectories: Dict[str, np.ndarray],
    spec: Dict[str, dict],
    A: np.ndarray,
    out_path: Path,
) -> None:
    """Plot phase portrait, distance-to-equilibrium convergence, and eigenvalue spectrum."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=200)
    d = A.shape[0]

    # (a) Phase portrait for (x_1, y_1)
    ax = axes[0]
    gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 15), np.linspace(-2.4, 2.4, 15))
    u = -A[0, 0] * gy
    v = A[0, 0] * gx
    ax.quiver(gx, gy, u, v, color="#CBD5E1", alpha=0.85, width=0.004, scale=28, zorder=1)
    for name, traj in trajectories.items():
        # Clip runaway trajectories visually while keeping markers readable
        px = np.clip(traj[:, 0], -2.6, 2.6)
        py = np.clip(traj[:, d], -2.6, 2.6)
        ax.plot(px, py, label=name, color=PALETTE[name], lw=1.7, alpha=0.9, zorder=3)
        ax.scatter(traj[0, 0], traj[0, d], color="black", s=26, zorder=4)
    ax.scatter([0], [0], marker="*", s=160, color="#111827", edgecolor="white", linewidth=0.6, zorder=5, label="Nash (0,0)")
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x_1$ (Min player)")
    ax.set_ylabel(r"$y_1$ (Max player)")
    ax.set_title("(a) Phase Portrait (First Coordinate Pair)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    # (b) Distance to equilibrium (log scale)
    ax = axes[1]
    for name, traj in trajectories.items():
        dist = np.linalg.norm(traj, axis=1)
        ax.semilogy(
            np.arange(len(dist)),
            np.clip(dist, 1e-12, 1e4),
            label=f"{name} (ρ={spec[name]['spectral_radius']:.3f})",
            color=PALETTE[name],
            lw=2.0,
        )
    ax.axhline(1e-2, color="#64748B", ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("Iteration $t$")
    ax.set_ylabel(r"Distance to Nash $\|z_t - z^*\|_2$")
    ax.set_title("(b) Convergence / Divergence Rate")
    ax.set_ylim(1e-5, 1e2)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=7.8)

    # (c) Eigenvalue spectrum vs unit circle
    ax = axes[2]
    theta = np.linspace(0, 2 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), color="#111827", ls="--", lw=1.2, label=r"$|\lambda| = 1$ boundary")
    markers = {"SimGDA": "x", "AltGDA": "s", "Extragradient": "o", "OGDA": "^", "ConsensusOpt": "D"}
    for name, info in spec.items():
        re = np.array(info["eigvals_real"])
        im = np.array(info["eigvals_imag"])
        ax.scatter(
            re,
            im,
            label=name,
            color=PALETTE[name],
            marker=markers[name],
            s=52,
            alpha=0.9,
            edgecolors="white" if markers[name] != "x" else None,
            linewidths=0.4,
            zorder=4,
        )
    ax.set_xlim(0.40, 1.12)
    ax.set_ylim(-0.42, 0.42)
    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")
    ax.set_title("(c) Discrete Operator Eigenvalues (Zoomed)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.suptitle("Analytical Bilinear Zero-Sum Game: Exact Equilibrium Stability Analysis", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_mog_results(results: Dict[str, Any], out_path: Path) -> None:
    """Plot 2D 8-Gaussian ring sample clouds and quantitative convergence curves."""
    _apply_style()
    methods = list(results.keys())
    n_cols = len(methods) + 1
    fig = plt.figure(figsize=(3.3 * n_cols, 7.6), dpi=200)
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.28)

    # First panel: Real data reference
    first = results[methods[0]]
    real_eval = first["real_eval"]
    centers = first["centers"]

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.scatter(real_eval[:, 0], real_eval[:, 1], s=4, alpha=0.35, color="#334155")
    ax0.scatter(centers[:, 0], centers[:, 1], s=42, marker="x", color="#DC2626", lw=1.4, label="True modes")
    ax0.set_xlim(-3.0, 3.0)
    ax0.set_ylim(-3.0, 3.0)
    ax0.set_aspect("equal")
    ax0.set_title("Ground Truth\n(8/8 modes, 100% HQ)")
    ax0.legend(loc="upper right", fontsize=7)

    # Generated sample clouds
    for idx, m in enumerate(methods):
        ax = fig.add_subplot(gs[0, idx + 1])
        pts = results[m]["final_samples"]
        fm = results[m]["final_metrics"]
        ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.38, color=PALETTE[m])
        ax.scatter(centers[:, 0], centers[:, 1], s=36, marker="x", color="#111827", lw=1.1, alpha=0.8)
        ax.set_xlim(-3.0, 3.0)
        ax.set_ylim(-3.0, 3.0)
        ax.set_aspect("equal")
        ax.set_title(
            f"{LABELS[m]}\n({fm['mode_coverage']}/8 modes, {100.0 * fm['high_quality_rate']:.1f}% HQ)"
        )

    # Second row: 3 wide diagnostic curves
    ax_a = fig.add_subplot(gs[1, 0:2])
    ax_b = fig.add_subplot(gs[1, 2:3])
    ax_c = fig.add_subplot(gs[1, 3:5])
    for m in methods:
        h = results[m]["history"]
        steps = h["eval_step"]
        ax_a.plot(steps, h["swd"], label=LABELS[m], color=PALETTE[m], lw=2.0, marker="o", ms=3)
        ax_b.plot(steps, h["mode_coverage"], label=LABELS[m], color=PALETTE[m], lw=2.0, marker="s", ms=3)
        ax_c.plot(steps, h["exploitability"], label=LABELS[m], color=PALETTE[m], lw=2.0, marker="^", ms=3)

    ax_a.set_title("(a) Sliced Wasserstein-1 Distance (↓)")
    ax_a.set_xlabel("Generator step")
    ax_a.set_ylabel("SWD")
    ax_a.legend(frameon=True, framealpha=0.9)

    ax_b.set_title("(b) Mode Coverage (/8)")
    ax_b.set_xlabel("Generator step")
    ax_b.set_ylabel("Modes")
    ax_b.set_ylim(-0.3, 8.6)
    ax_b.set_yticks([0, 2, 4, 6, 8])

    ax_c.set_title("(c) Local Exploitability Proxy (↓)")
    ax_c.set_xlabel("Generator step")
    ax_c.set_ylabel(r"$\Delta_D + \Delta_G$")
    ax_c.legend(frameon=True, framealpha=0.9)

    fig.suptitle("2D 8-Gaussian Ring Generative Game: Mode Collapse vs. Equilibrium Stability", fontsize=13, fontweight="bold", y=1.01)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_real_samples_grid(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    out_path: Path,
    examples_per_class: int = 6,
) -> None:
    """Display representative real images from each class in `synth_shapes`."""
    _apply_style()
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, examples_per_class, figsize=(examples_per_class * 1.15, n_classes * 1.05), dpi=180)
    for c in range(n_classes):
        idxs = np.where(labels == c)[0][:examples_per_class]
        for j in range(examples_per_class):
            ax = axes[c, j]
            img = (images[idxs[j], 0] + 1.0) * 0.5
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.set_ylabel(class_names[c], rotation=0, ha="right", va="center", fontsize=9, fontweight="bold", labelpad=8)
    fig.suptitle("Representative Real Samples from synth_shapes (28×28, 8 Balanced Modes)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _make_mosaic(imgs: np.ndarray, nrows: int = 6, ncols: int = 6, pad: int = 2) -> np.ndarray:
    """Tile (N, 1, H, W) images in [-1, 1] into a clean 2D mosaic in [0, 1]."""
    H, W = imgs.shape[2], imgs.shape[3]
    canvas = np.full((nrows * H + (nrows + 1) * pad, ncols * W + (ncols + 1) * pad), 0.18, dtype=np.float32)
    for r in range(nrows):
        for c in range(ncols):
            idx = r * ncols + c
            if idx >= len(imgs):
                break
            tile = np.clip((imgs[idx, 0] + 1.0) * 0.5, 0.0, 1.0)
            y0 = pad + r * (H + pad)
            x0 = pad + c * (W + pad)
            canvas[y0 : y0 + H, x0 : x0 + W] = tile
    return canvas


def plot_imaging_samples_comparison(
    real_imgs: np.ndarray,
    method_grids: Dict[str, np.ndarray],
    summary_stats: Dict[str, dict],
    out_path: Path,
) -> None:
    """Side-by-side 6x6 sample mosaics for ground truth and all GAN game variants."""
    _apply_style()
    methods = list(method_grids.keys())
    n_panels = len(methods) + 1
    fig, axes = plt.subplots(1, n_panels, figsize=(3.2 * n_panels, 3.65), dpi=200)

    axes[0].imshow(_make_mosaic(real_imgs[:36], 6, 6), cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("Real Data\n(FFD = 0.0, 8/8 modes)")
    axes[0].axis("off")

    for i, m in enumerate(methods):
        ax = axes[i + 1]
        ax.imshow(_make_mosaic(method_grids[m][:36], 6, 6), cmap="gray", vmin=0.0, vmax=1.0)
        st = summary_stats[m]
        ax.set_title(
            f"{LABELS[m]}\n(FFD={st['ffd_mean']:.2f}, {st['mode_coverage_mean']:.1f}/8 modes)"
        )
        ax.axis("off")

    fig.suptitle("28×28 Multi-Modal Imaging: Generated Sample Quality Comparison (Seed 42)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_imaging_curves(
    per_method_runs: Dict[str, list[Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Plot 2x2 multi-seed mean +/- std curves for quality and game-stability metrics."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=200)

    panels = [
        (axes[0, 0], "ffd", "FFD (↓)", "(a) Fréchet Feature Distance (FFD ↓)"),
        (axes[0, 1], "inception_score", "IS (↑)", "(b) Inception-style Score (IS ↑)"),
        (axes[1, 0], "lip_mean", r"$\mathbb{E}[\|\nabla_x D(\hat{x})\|_2]$", "(c) Empirical Input Lipschitz Norm"),
        (axes[1, 1], "exploitability", r"$\Delta_D + \Delta_G$ (↓, game-scaled)", "(d) Local Nash Exploitability Proxy"),
    ]

    for ax, key, ylabel, title in panels:
        for m, runs in per_method_runs.items():
            steps = np.array(runs[0]["history"]["eval_step"])
            vals = np.stack([np.array(r["history"][key], dtype=np.float64) for r in runs], axis=0)
            mean = vals.mean(axis=0)
            std = vals.std(axis=0)
            ax.plot(steps, mean, label=LABELS[m], color=PALETTE[m], lw=2.1, marker="o", ms=3.5)
            ax.fill_between(steps, mean - std, mean + std, color=PALETTE[m], alpha=0.16)
        if key == "lip_mean":
            ax.axhline(1.0, color="#111827", ls="--", lw=1.1, label="1-Lipschitz target")
        ax.set_title(title)
        ax.set_xlabel("Generator iteration")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=True, framealpha=0.9)

    n_seeds = len(next(iter(per_method_runs.values())))
    seed_label = "1 Seed" if n_seeds == 1 else f"Mean ± 1 Std, {n_seeds} Seeds"
    fig.suptitle(f"Multi-Seed Training Dynamics & Equilibrium Diagnostics ({seed_label})", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_mode_histograms(
    per_method_runs: Dict[str, list[Dict[str, Any]]],
    class_names: list[str],
    out_path: Path,
) -> None:
    """Plot per-mode generated frequency vs. uniform ground-truth distribution."""
    _apply_style()
    methods = list(per_method_runs.keys())
    n_classes = len(class_names)
    fig, axes = plt.subplots(1, len(methods), figsize=(3.8 * len(methods), 3.6), dpi=200, sharey=True)
    if len(methods) == 1:
        axes = [axes]
    x = np.arange(n_classes)
    uniform = 1.0 / n_classes

    for ax, m in zip(axes, methods):
        probs = np.stack([np.array(r["final_metrics"]["mode_probs"]) for r in per_method_runs[m]], axis=0)
        mean_p = probs.mean(axis=0)
        std_p = probs.std(axis=0)
        ax.bar(x, mean_p, yerr=std_p, color=PALETTE[m], alpha=0.88, capsize=2.5, edgecolor="white")
        ax.axhline(uniform, color="#111827", ls="--", lw=1.2, label=f"Target ({uniform:.3f})")
        kl_mean = float(np.mean([r["final_metrics"]["mode_kl"] for r in per_method_runs[m]]))
        ent_mean = float(np.mean([r["final_metrics"]["entropy_ratio"] for r in per_method_runs[m]]))
        ax.set_title(f"{LABELS[m]}\nKL={kl_mean:.3f}, Ent={ent_mean:.3f}")
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=38, ha="right", fontsize=8)
        ax.legend(loc="upper right", fontsize=7.5)
    axes[0].set_ylabel("Generated class probability")
    n_seeds = len(next(iter(per_method_runs.values())))
    seed_label = "1 Seed" if n_seeds == 1 else f"Mean ± Std, {n_seeds} Seeds"
    fig.suptitle(f"Mode Balance & Mode Collapse Analysis Across Game Formulations ({seed_label})", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ncritic_ablation(ablation_results: Dict[str, dict], out_path: Path) -> None:
    """Plot effect of critic-to-generator ratio n_critic on WGAN-GP equilibrium quality."""
    _apply_style()
    ns = sorted(int(k) for k in ablation_results.keys())
    ffd = [ablation_results[str(n)]["ffd"] for n in ns]
    kl = [ablation_results[str(n)]["mode_kl"] for n in ns]
    lip = [ablation_results[str(n)]["final_lip_mean"] for n in ns]
    rt = [ablation_results[str(n)]["runtime_sec"] for n in ns]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), dpi=200)
    x = np.arange(len(ns))
    labels = [f"$n_c = {n}$" for n in ns]

    axes[0].bar(x, ffd, color="#009E73", width=0.55, edgecolor="white")
    for i, v in enumerate(ffd):
        axes[0].text(i, v + max(ffd) * 0.03, f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_title("(a) Image Quality (FFD ↓)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("FFD")

    axes[1].bar(x, kl, color="#0072B2", width=0.55, edgecolor="white")
    for i, v in enumerate(kl):
        axes[1].text(i, v + max(max(kl), 1e-3) * 0.03, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_title("(b) Mode Balance (KL ↓)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel(r"$D_{\mathrm{KL}}(\hat{p} \| u)$")

    axes[2].bar(x, lip, color="#CC79A7", width=0.55, edgecolor="white", label="Mean grad norm")
    axes[2].axhline(1.0, color="#111827", ls="--", lw=1.2, label="1-Lipschitz target")
    for i, v in enumerate(lip):
        y_pos = v + 0.05 if v >= 0.98 or v <= 0.80 else max(v + 0.11, 1.04)
        axes[2].text(i, y_pos, f"{v:.2f}\n({rt[i]:.0f}s)", ha="center", va="bottom", fontsize=8)
    axes[2].set_title("(c) Lipschitz Enforcement & Cost")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel(r"$\mathbb{E}[\|\nabla_x D(\hat{x})\|_2]$")
    axes[2].set_ylim(0, max(1.4, max(lip) * 1.28))
    axes[2].legend(loc="lower right", fontsize=8)

    fig.suptitle("WGAN-GP Stackelberg Approximation Ablation: Critic-to-Generator Update Ratio $n_c$", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
