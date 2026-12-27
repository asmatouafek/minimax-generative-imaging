"""Analytical bilinear zero-sum game dynamics and Jacobian stability analysis.

Consider the two-player zero-sum bilinear game:
    min_x max_y  L(x, y) = x^T A y

with unique pure Nash equilibrium z* = (x*, y*) = (0, 0).
The simultaneous gradient vector field is:
    v(x, y) = (nabla_x L, -nabla_y L) = (A y, -A^T x) = J z

where J is purely skew-symmetric (all eigenvalues lie on the imaginary axis).
This module implements exact discrete-time update maps and eigenvalue spectra for:
    - SimGDA: Simultaneous Gradient Descent-Ascent
    - AltGDA: Alternating Gradient Descent-Ascent
    - EG:     Extragradient (Korpelevich, 1976)
    - OGDA:   Optimistic Gradient Descent-Ascent (Daskalakis et al., 2018)
    - CO:     Consensus Optimization (Mescheder et al., 2017)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def make_bilinear_matrix(dim: int = 2, scale: float = 1.0, condition_ratio: float = 1.5) -> np.ndarray:
    """Create a well-conditioned diagonal bilinear payoff matrix A."""
    diag = np.linspace(scale, scale * condition_ratio, dim)
    return np.diag(diag).astype(np.float64)


def game_jacobian(A: np.ndarray) -> np.ndarray:
    """Return the simultaneous game Jacobian J for v(z) = (A y, -A^T x)."""
    d = A.shape[0]
    zeros = np.zeros((d, d), dtype=np.float64)
    return np.block([[zeros, A], [-A.T, zeros]])


def symmetric_antisymmetric_split(J: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose Jacobian J = S + Q into symmetric (potential) and skew (Hamiltonian) parts."""
    S = 0.5 * (J + J.T)
    Q = 0.5 * (J - J.T)
    return S, Q


def vector_field(z: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Evaluate simultaneous gradient v(z) = J z for min_x max_y x^T A y."""
    d = A.shape[0]
    x, y = z[:d], z[d:]
    gx = A @ y
    gy = -A.T @ x
    return np.concatenate([gx, gy])


def discrete_update_operators(
    A: np.ndarray,
    lr: float = 0.08,
    co_gamma: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Construct exact linear iteration matrices M (z_{t+1} = M z_t) for each optimizer.

    Note: OGDA uses augmented state [z_t; z_{t-1}] so its state matrix has size 4d x 4d.
    """
    J = game_jacobian(A)
    n = J.shape[0]
    I = np.eye(n, dtype=np.float64)
    d = A.shape[0]

    # SimGDA: z_{t+1} = (I - eta J) z_t
    M_sim = I - lr * J

    # AltGDA: x_{t+1} = x_t - eta A y_t; y_{t+1} = y_t + eta A^T x_{t+1}
    M_alt_x = np.block([[np.eye(d), -lr * A], [np.zeros((d, d)), np.eye(d)]])
    M_alt_y = np.block([[np.eye(d), np.zeros((d, d))], [lr * A.T, np.eye(d)]])
    M_alt = M_alt_y @ M_alt_x

    # Extragradient: z_{t+1} = z_t - eta J (z_t - eta J z_t) = (I - eta J + eta^2 J^2) z_t
    M_eg = I - lr * J + (lr ** 2) * (J @ J)

    # OGDA (augmented state [z_t; z_{t-1}]):
    # z_{t+1} = z_t - 2 eta J z_t + eta J z_{t-1}
    M_ogda = np.block([[I - 2.0 * lr * J, lr * J], [I, np.zeros((n, n))]])

    # Consensus Optimization: z_{t+1} = z_t - eta (v(z_t) + gamma * nabla_z (1/2 ||v(z_t)||^2))
    # Since v(z) = J z, 1/2 ||v||^2 = 1/2 z^T J^T J z, so gradient is J^T J z.
    M_co = I - lr * (J + co_gamma * (J.T @ J))

    return {
        "SimGDA": M_sim,
        "AltGDA": M_alt,
        "Extragradient": M_eg,
        "OGDA": M_ogda,
        "ConsensusOpt": M_co,
    }


def spectral_summary(operators: Dict[str, np.ndarray]) -> Dict[str, dict]:
    """Compute eigenvalues and spectral radius for each discrete update operator."""
    summary: Dict[str, dict] = {}
    for name, M in operators.items():
        eigvals = np.linalg.eigvals(M)
        rho = float(np.max(np.abs(eigvals)))
        summary[name] = {
            "spectral_radius": rho,
            "is_contractive": bool(rho < 1.0 - 1e-9),
            "eigvals_real": [float(v.real) for v in eigvals],
            "eigvals_imag": [float(v.imag) for v in eigvals],
        }
    return summary


def simulate_bilinear_games(
    A: np.ndarray,
    init_x: np.ndarray,
    init_y: np.ndarray,
    steps: int = 250,
    lr: float = 0.08,
    co_gamma: float = 0.25,
    ogda_lr: float | None = None,
    eg_lr: float | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
    """Simulate trajectories z_0..z_steps for all five game dynamics algorithms."""
    ogda_lr = lr if ogda_lr is None else ogda_lr
    eg_lr = lr if eg_lr is None else eg_lr

    d = A.shape[0]
    z0 = np.concatenate([np.asarray(init_x, dtype=np.float64), np.asarray(init_y, dtype=np.float64)])
    J = game_jacobian(A)
    operators = discrete_update_operators(A, lr=lr, co_gamma=co_gamma)
    # Override EG and OGDA matrices if custom step sizes supplied
    I = np.eye(2 * d, dtype=np.float64)
    if eg_lr != lr:
        operators["Extragradient"] = I - eg_lr * J + (eg_lr ** 2) * (J @ J)
    if ogda_lr != lr:
        operators["OGDA"] = np.block([[I - 2.0 * ogda_lr * J, ogda_lr * J], [I, np.zeros((2 * d, 2 * d))]])

    trajectories: Dict[str, np.ndarray] = {}
    for name in ("SimGDA", "AltGDA", "Extragradient", "ConsensusOpt"):
        M = operators[name]
        traj = np.zeros((steps + 1, 2 * d), dtype=np.float64)
        traj[0] = z0
        for t in range(steps):
            traj[t + 1] = M @ traj[t]
        trajectories[name] = traj

    # OGDA initialized with z_{-1} = z_0
    M_og = operators["OGDA"]
    state = np.concatenate([z0, z0])
    traj_og = np.zeros((steps + 1, 2 * d), dtype=np.float64)
    traj_og[0] = z0
    for t in range(steps):
        state = M_og @ state
        traj_og[t + 1] = state[: 2 * d]
    trajectories["OGDA"] = traj_og

    spec = spectral_summary(operators)
    for name, traj in trajectories.items():
        dists = np.linalg.norm(traj, axis=1)
        spec[name]["initial_dist"] = float(dists[0])
        spec[name]["final_dist"] = float(dists[-1])
        spec[name]["log_distance_ratio"] = float(np.log10(max(dists[-1], 1e-16) / max(dists[0], 1e-16)))
        spec[name]["final_loss"] = float(traj[-1, :d] @ (A @ traj[-1, d:]))
    return trajectories, spec
