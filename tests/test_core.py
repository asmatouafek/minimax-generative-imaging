"""Unit tests for data generation, game dynamics, GAN losses, models, and metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import SHAPE_NAMES, generate_synth_shapes, mog_ring_centers, sample_mog_ring
from src.game_dynamics import (
    discrete_update_operators,
    game_jacobian,
    make_bilinear_matrix,
    simulate_bilinear_games,
    symmetric_antisymmetric_split,
)
from src.losses import SUPPORTED_METHODS, compute_d_loss, compute_g_loss, r1_gradient_penalty, wgan_gradient_penalty
from src.metrics import (
    empirical_lipschitz_ratio,
    estimate_local_exploitability,
    evaluate_generated_images,
    evaluate_mog_samples,
    frechet_distance,
    rbf_mmd,
    sliced_wasserstein_distance,
)
from src.models import ImageDiscriminator, ImageGenerator, MLPDiscriminator2D, MLPGenerator2D, ShapeModeClassifier


class TestGameDynamics(unittest.TestCase):
    def test_jacobian_is_skew_symmetric(self) -> None:
        A = make_bilinear_matrix(dim=2, scale=1.0, condition_ratio=1.5)
        J = game_jacobian(A)
        S, Q = symmetric_antisymmetric_split(J)
        self.assertAlmostEqual(float(np.linalg.norm(S)), 0.0, places=12)
        self.assertGreater(float(np.linalg.norm(Q)), 0.0)

    def test_contraction_properties(self) -> None:
        A = make_bilinear_matrix(dim=2, scale=1.0, condition_ratio=1.5)
        _, spec = simulate_bilinear_games(
            A=A,
            init_x=np.array([1.5, -1.0]),
            init_y=np.array([1.2, 1.4]),
            steps=250,
            lr=0.20,
            co_gamma=0.5,
        )
        # SimGDA must diverge (spectral radius > 1)
        self.assertGreater(spec["SimGDA"]["spectral_radius"], 1.0)
        # Extragradient, OGDA, and ConsensusOpt must contract (spectral radius < 1)
        for name in ("Extragradient", "OGDA", "ConsensusOpt"):
            self.assertLess(spec[name]["spectral_radius"], 1.0, msg=f"{name} should contract")
            self.assertLess(spec[name]["final_dist"], 1e-1, msg=f"{name} should converge toward 0")

    def test_operators_shapes(self) -> None:
        A = make_bilinear_matrix(dim=2)
        ops = discrete_update_operators(A, lr=0.05)
        self.assertEqual(ops["SimGDA"].shape, (4, 4))
        self.assertEqual(ops["AltGDA"].shape, (4, 4))
        self.assertEqual(ops["Extragradient"].shape, (4, 4))
        self.assertEqual(ops["ConsensusOpt"].shape, (4, 4))
        self.assertEqual(ops["OGDA"].shape, (8, 8))


class TestData(unittest.TestCase):
    def test_mog_ring_determinism_and_shape(self) -> None:
        p1, y1 = sample_mog_ring(200, n_modes=8, seed=123)
        p2, y2 = sample_mog_ring(200, n_modes=8, seed=123)
        np.testing.assert_allclose(p1, p2)
        np.testing.assert_array_equal(y1, y2)
        self.assertEqual(p1.shape, (200, 2))
        self.assertEqual(mog_ring_centers(8).shape, (8, 2))

    def test_synth_shapes_range_and_balance(self) -> None:
        imgs, lbls = generate_synth_shapes(80, n_classes=8, image_size=28, seed=7)
        self.assertEqual(imgs.shape, (80, 1, 28, 28))
        self.assertGreaterEqual(float(imgs.min()), -1.0)
        self.assertLessEqual(float(imgs.max()), 1.0)
        counts = torch.bincount(lbls, minlength=len(SHAPE_NAMES))
        self.assertTrue(torch.all(counts == 10))


class TestModelsAndLosses(unittest.TestCase):
    def test_2d_models_and_losses(self) -> None:
        G = MLPGenerator2D(latent_dim=8, hidden_dim=32)
        D = MLPDiscriminator2D(hidden_dim=32)
        real = torch.randn(16, 2)
        z = torch.randn(16, 8)
        fake = G(z)
        self.assertEqual(fake.shape, (16, 2))

        for m in SUPPORTED_METHODS:
            dl, stats = compute_d_loss(m, D, real, fake, gp_lambda=1.0, r1_gamma=0.5)
            gl = compute_g_loss(m, D, fake)
            self.assertTrue(torch.isfinite(dl), msg=f"D loss non-finite for {m}")
            self.assertTrue(torch.isfinite(gl), msg=f"G loss non-finite for {m}")
            self.assertIn("d_real_mean", stats)

    def test_image_models_and_penalties(self) -> None:
        G = ImageGenerator(latent_dim=16, base_channels=16)
        D = ImageDiscriminator(base_channels=8)
        clf = ShapeModeClassifier(n_classes=8, feat_dim=32)

        real = torch.randn(8, 1, 28, 28).clamp(-1.0, 1.0)
        fake = G(torch.randn(8, 16))
        self.assertEqual(fake.shape, (8, 1, 28, 28))
        self.assertEqual(D(fake).shape, (8,))
        self.assertEqual(clf(fake).shape, (8, 8))

        r1 = r1_gradient_penalty(D, real)
        gp, gnorm = wgan_gradient_penalty(D, real, fake)
        self.assertGreaterEqual(float(r1.item()), 0.0)
        self.assertGreaterEqual(float(gp.item()), 0.0)
        self.assertGreater(gnorm, 0.0)

        lip = empirical_lipschitz_ratio(D, real, fake)
        self.assertGreaterEqual(lip["lip_max"], lip["lip_mean"])

        expl = estimate_local_exploitability(
            method="wgan_gp",
            generator=G,
            discriminator=D,
            real_batch=real,
            latent_dim=16,
            device=torch.device("cpu"),
            inner_steps=2,
        )
        self.assertGreaterEqual(expl["exploitability_proxy"], 0.0)


class TestMetrics(unittest.TestCase):
    def test_identical_distributions_near_zero(self) -> None:
        pts, _ = sample_mog_ring(500, n_modes=8, std=0.06, seed=42)
        centers = mog_ring_centers(8)
        self.assertAlmostEqual(sliced_wasserstein_distance(pts, pts), 0.0, places=6)
        self.assertAlmostEqual(rbf_mmd(pts, pts), 0.0, places=6)
        m = evaluate_mog_samples(pts, pts, centers, std=0.06)
        self.assertEqual(m["mode_coverage"], 8)
        self.assertGreater(m["high_quality_rate"], 0.99)

    def test_frechet_distance_zero_for_identical_gaussians(self) -> None:
        mu = np.zeros(8)
        cov = np.eye(8)
        self.assertAlmostEqual(frechet_distance(mu, cov, mu, cov), 0.0, places=5)

    def test_evaluate_generated_images(self) -> None:
        clf = ShapeModeClassifier(n_classes=8, feat_dim=16)
        imgs, _ = generate_synth_shapes(64, n_classes=8, seed=9)
        res = evaluate_generated_images(clf, imgs, imgs, n_classes=8, device=torch.device("cpu"))
        self.assertAlmostEqual(res["ffd"], 0.0, places=3)
        self.assertGreaterEqual(res["inception_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
