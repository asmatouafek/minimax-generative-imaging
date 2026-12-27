# Minimax Generative Imaging: Game-Theoretic Equilibrium & Stability Analysis

A self-contained, reproducible computer vision and machine learning study investigating **Generative Adversarial Networks (GANs)** as two-player zero-sum and non-zero-sum games. All experiments run cleanly on CPU with deterministic seeds and require no internet access by default.

## Highlights

- **Analytical Equilibrium Theory ([`src/game_dynamics.py`](src/game_dynamics.py)):** Exact Jacobian decomposition ($J = S + Q$), discrete update operators, phase portraits, and eigenvalue spectra for **SimGDA**, **AltGDA**, **Extragradient (EG)**, **OGDA**, and **Consensus Optimization (CO)** on a bilinear zero-sum game.
- **2D Multi-Modal Generative Game ([`src/train_2d.py`](src/train_2d.py)):** Controlled 8-Gaussian ring benchmark comparing **Vanilla JS-GAN**, **NS-GAN**, **R1-GAN**, and **WGAN-GP** using mode coverage, high-quality sample rate, KL divergence, Sliced Wasserstein-1 distance, RBF-MMD², empirical Lipschitz norm, and local Nash exploitability.
- **28×28 Multi-Modal Imaging Benchmark ([`src/train_images.py`](src/train_images.py)):** Reproducible offline 8-class anti-aliased geometric glyph dataset (`synth_shapes`, plus optional `--dataset mnist`), multi-seed comparison (3 seeds, mean ± std) evaluated with **Fréchet Feature Distance (FFD)**, **Inception-style Score (IS)**, **mode coverage & KL**, **nearest-neighbor memorization check**, **input-space Lipschitz norm**, and **local duality-gap exploitability**.
- **Stackelberg Approximation Ablation:** Measures the effect of critic-to-generator update ratio $n_c \in \{1, 3, 5\}$ on WGAN-GP equilibrium quality, Lipschitz enforcement, and compute cost.
- **Full Explanatory Report:** See [`REPORT.md`](REPORT.md) for the mathematical problem formulation, game-theoretic model, methodology, quantitative tables, figures, and critical analysis.

## Repository Structure

```text
.
├── configs/
│   ├── bilinear_2d.json          # Bilinear zero-sum game parameters
│   ├── mog_2d.json               # 2D 8-Gaussian ring GAN parameters
│   └── synth_shapes.json         # 28x28 imaging benchmark & ablation parameters
├── src/
│   ├── data.py                   # 2D MoG ring, offline synth_shapes, optional MNIST
│   ├── game_dynamics.py          # Analytical bilinear games & spectral analysis
│   ├── models.py                 # 2D MLPs, 28x28 Conv GANs, ShapeModeClassifier
│   ├── losses.py                 # JS minimax, NS-GAN, R1 penalty, WGAN-GP
│   ├── metrics.py                # FFD, IS, SWD, MMD^2, mode KL, Lipschitz, exploitability
│   ├── train_2d.py               # 2D generative game training loops
│   ├── train_images.py           # 28x28 imaging training loops + evaluator training
│   ├── plotting.py               # Publication-quality matplotlib figures
│   └── utils.py                  # Deterministic seeding, JSON I/O, timers
├── scripts/
│   ├── run_bilinear_exp.py       # Experiment 1: Bilinear equilibrium stability
│   ├── run_mog_exp.py            # Experiment 2: 2D 8-Gaussian ring comparison
│   ├── run_imaging_exp.py        # Experiment 3: 28x28 imaging + n_critic ablation
│   └── run_all.py                # Master reproducible pipeline
├── tests/
│   └── test_core.py              # Unit tests (unittest)
├── results/
│   ├── metrics/                  # JSON and CSV outputs backing REPORT.md
│   └── figures/                  # Generated PNG figures
├── REPORT.md                     # Explanatory academic report
└── requirements.txt              # Minimal Python dependencies
```

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 3. Reproduce All Experiments

```bash
python scripts/run_all.py
```

Or run individual experiments:

```bash
python scripts/run_bilinear_exp.py --config configs/bilinear_2d.json
python scripts/run_mog_exp.py --config configs/mog_2d.json
python scripts/run_imaging_exp.py --config configs/synth_shapes.json
```

Quick smoke run (1 seed, fewer steps):

```bash
python scripts/run_imaging_exp.py --quick
```

Run on real **MNIST** (requires network access or a cached `data/` folder):

```bash
python scripts/run_imaging_exp.py --dataset mnist --quick
```

## Reproducibility

- Every experiment loads explicit hyperparameters from `configs/*.json`.
- Random seeds for Python, NumPy, and PyTorch (including isolated noise generators for fixed evaluation grids and DataLoader shuffling) are controlled via `src/utils.py`.
- All metrics reported in [`REPORT.md`](REPORT.md) are automatically exported to `results/metrics/` as JSON and CSV.

## References

1. Goodfellow et al. (2014). *Generative Adversarial Nets.* NeurIPS.
2. Arjovsky et al. (2017). *Wasserstein Generative Adversarial Networks.* ICML.
3. Gulrajani et al. (2017). *Improved Training of Wasserstein GANs.* NeurIPS.
4. Mescheder et al. (2017). *The Numerics of GANs.* NeurIPS.
5. Mescheder et al. (2018). *Which Training Methods for GANs do actually Converge?* ICML.
6. Daskalakis et al. (2018). *Training GANs with Optimism.* ICLR.
7. Korpelevich (1976). *The Extragradient Method for Finding Saddle Points.* Ekonomika i Matematicheskie Metody.
