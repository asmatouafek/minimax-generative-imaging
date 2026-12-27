"""Run Experiment 1: Analytical 2D/4D Bilinear Zero-Sum Game & Stability Analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.game_dynamics import (
    game_jacobian,
    make_bilinear_matrix,
    simulate_bilinear_games,
    symmetric_antisymmetric_split,
)
from src.plotting import plot_bilinear_dynamics
from src.utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilinear zero-sum game equilibrium experiment.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "bilinear_2d.json"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    cfg = load_json(args.config)
    out_dir = Path(args.out_dir)

    init_x = np.array(cfg["init_x"], dtype=np.float64)
    init_y = np.array(cfg["init_y"], dtype=np.float64)
    A = make_bilinear_matrix(dim=len(init_x), scale=float(cfg["matrix_scale"]), condition_ratio=1.5)
    J = game_jacobian(A)
    S, Q = symmetric_antisymmetric_split(J)

    trajectories, spec = simulate_bilinear_games(
        A=A,
        init_x=init_x,
        init_y=init_y,
        steps=int(cfg["steps"]),
        lr=float(cfg["lr"]),
        co_gamma=float(cfg["co_gamma"]),
        ogda_lr=float(cfg.get("ogda_lr", cfg["lr"])),
        eg_lr=float(cfg.get("eg_lr", cfg["lr"])),
    )

    payload = {
        "matrix_A_diag": [float(v) for v in np.diag(A)],
        "jacobian_symmetric_fro_norm": float(np.linalg.norm(S, "fro")),
        "jacobian_antisymmetric_fro_norm": float(np.linalg.norm(Q, "fro")),
        "config": cfg,
        "methods": spec,
    }
    save_json(payload, out_dir / "metrics" / "bilinear_summary.json")
    plot_bilinear_dynamics(trajectories, spec, A, out_dir / "figures" / "fig1_bilinear_dynamics.png")

    print("=== Experiment 1: Analytical Bilinear Zero-Sum Game ===")
    print(f"||S||_F = {payload['jacobian_symmetric_fro_norm']:.4f}, ||Q||_F = {payload['jacobian_antisymmetric_fro_norm']:.4f}")
    print(f"{'Method':<16} {'rho(M)':>8} {'Contractive':>12} {'Final ||z||':>14} {'log10(dT/d0)':>14}")
    for name, info in spec.items():
        print(
            f"{name:<16} {info['spectral_radius']:>8.4f} {str(info['is_contractive']):>12} "
            f"{info['final_dist']:>14.3e} {info['log_distance_ratio']:>14.2f}"
        )


if __name__ == "__main__":
    main()
