# Minimax Generative Imaging: Game-Theoretic Equilibrium, Stability, and Mode Collapse Analysis

**Author:** Asma Touafek  
**Repository:** [`minimax-generative-imaging`](https://github.com/asmatouafek/minimax-generative-imaging)  
**Environment:** Python 3.12 · PyTorch 2.11 (CPU) · Fully Deterministic & Reproducible

---

## Abstract

Generative Adversarial Networks (GANs) recast generative modeling of images as a two-player game between a **generator** $G_\theta$ and a **discriminator/critic** $D_\phi$. Despite empirical success, standard gradient descent-ascent (GDA) frequently diverges, cycles, or collapses to a subset of data modes—pathologies rooted directly in the game's **non-convex/non-concave saddle-point geometry** and **skew-symmetric Jacobian dynamics**.

This project builds a reproducible, CPU-friendly experimental environment that systematically bridges **game-theoretic equilibrium theory** and **computer vision imaging**. Across three progressive benchmarks—(1) an **analytical bilinear zero-sum game**, (2) a **2D 8-Gaussian ring generative game**, and (3) a **multi-seed 28×28 multi-modal imaging dataset** (`synth_shapes`)—we compare **Vanilla Minimax JS-GAN**, **Non-Saturating GAN (NS-GAN)**, **$R_1$-Regularized GAN ($R_1$-GAN)**, and **Wasserstein GAN with Gradient Penalty (WGAN-GP)**, alongside a **Stackelberg update-ratio ablation** ($n_c \in \{1, 3, 5\}$). Our results directly connect spectral contraction of discrete game operators to empirical image quality (**Fréchet Feature Distance**), **Inception-style Score**, **mode coverage/KL balance**, **input-space Lipschitz enforcement**, and **local Nash exploitability**.

---

## 1. Problem Formulation

Let $p_r$ denote an unknown target image distribution over $\mathcal{X} \subseteq [-1, 1]^{C \times H \times W}$ (here $1 \times 28 \times 28$ grayscale images containing $K = 8$ distinct geometric glyph classes). Given a simple prior $p_z = \mathcal{N}(0, I_d)$ over latent codes $z \in \mathbb{R}^d$, a parametric generator $G_\theta : \mathbb{R}^d \to \mathcal{X}$ induces a push-forward distribution $p_\theta = (G_\theta)_\# p_z$.

The generative imaging objective is to find parameters $\theta^*$ such that a statistical divergence $\mathcal{D}(p_r, p_{\theta^*})$ is minimized:

$$\min_{\theta \in \Theta} \; \mathcal{D}(p_r, p_\theta).$$

Because $p_r$ is accessible only through finite i.i.d. samples $\{x_i\}_{i=1}^N \sim p_r$, classical maximum likelihood is intractable for implicit generators $G_\theta$. Instead, we introduce a variational adversary $D_\phi : \mathcal{X} \to \mathbb{R}$ and solve a **coupled two-player game** whose optimal critic estimates $\mathcal{D}(p_r, p_\theta)$ while the generator simultaneously seeks to minimize it.

Key computer vision challenges evaluated in this study:
1. **Perceptual / feature-space fidelity:** Do generated images match the target distribution's geometry and feature statistics?
2. **Mode coverage vs. mode collapse:** Does the generator recover all $K$ semantic modes with balanced probability mass $1/K$, rather than collapsing onto easy modes?
3. **Training stability across random seeds:** Are equilibrium outcomes reproducible across initializations, or highly sensitive to optimization variance?
4. **Generalization vs. memorization:** Are generated samples distinct from training exemplars rather than pixel-level copies?

---

## 2. Game-Theoretic Model

### 2.1 Zero-Sum Minimax Formulation (Vanilla JS-GAN)

In Goodfellow et al. (2014), generator $G_\theta$ and discriminator $D_\phi$ play a strictly **two-player zero-sum game** with payoff

$$V(\theta, \phi) = \mathbb{E}_{x \sim p_r}\!\left[\log \sigma(D_\phi(x))\right] + \mathbb{E}_{z \sim p_z}\!\left[\log\!\bigl(1 - \sigma(D_\phi(G_\theta(z)))\bigr)\right],$$

where $\sigma(u) = (1 + e^{-u})^{-1}$. Player $D$ maximizes $V$ while player $G$ minimizes $V$:

$$\min_{\theta} \max_{\phi} \; V(\theta, \phi).$$

For a fixed $G_\theta$, the unique optimal discriminator is $\sigma(D^*(x)) = \frac{p_r(x)}{p_r(x) + p_\theta(x)}$, reducing the outer objective to the **Jensen–Shannon divergence**:

$$V(\theta, \phi^*) = 2\,\mathrm{JS}(p_r \| p_\theta) - \log 4.$$

A pure **Nash equilibrium** $(\theta^*, \phi^*)$ satisfies the saddle-point inequalities:

$$V(\theta^*, \phi) \le V(\theta^*, \phi^*) \le V(\theta, \phi^*) \quad \forall\, \theta, \phi,$$

which uniquely yields $p_{\theta^*} = p_r$ and $D_{\phi^*}(x) = 0$ (i.e., $\sigma(D_{\phi^*}) = \tfrac{1}{2}$) in the nonparametric limit. In practice, using the numerically stable identity $\log(1 - \sigma(u)) = -\operatorname{softplus}(u)$, Vanilla JS-GAN suffers from **vanishing generator gradients** whenever $p_r$ and $p_\theta$ have nearly disjoint supports and $D_\phi$ becomes confident.

### 2.2 Asymmetric Non-Saturating Game (NS-GAN)

To mitigate vanishing gradients, the generator instead minimizes the **non-saturating objective**:

$$\mathcal{L}_G^{\text{NS}}(\theta, \phi) = -\mathbb{E}_{z \sim p_z}\!\left[\log \sigma(D_\phi(G_\theta(z)))\right] = \mathbb{E}_{z \sim p_z}\!\left[\operatorname{softplus}\!\bigl(-D_\phi(G_\theta(z))\bigr)\right],$$

while $D_\phi$ still maximizes $V(\theta, \phi)$. Crucially, this breaks **zero-sum symmetry**, turning the problem into a **general-sum bimatrix-like continuous game**. Near optimal $D^*$, the gradient follows $\nabla_\theta \bigl[\mathrm{KL}(p_\theta \| p_r) - 2\,\mathrm{JS}(p_r \| p_\theta)\bigr]$, whose reverse-KL term famously penalizes false samples more heavily than missed modes—inducing **mode collapse** and high variance.

### 2.3 Zero-Centered Gradient Regularization ($R_1$-GAN)

Mescheder et al. (2018) proved that unregularized simultaneous gradient descent can fail to converge even in simple Dirac-GAN games because the game Jacobian has **purely imaginary eigenvalues**. Adding the $R_1$ penalty on real data:

$$\mathcal{L}_D^{R_1}(\phi; \theta) = -\mathbb{E}_{x \sim p_r}[\log \sigma(D_\phi(x))] - \mathbb{E}_{z \sim p_z}[\log(1 - \sigma(D_\phi(G_\theta(z))))] + \frac{\gamma}{2}\,\mathbb{E}_{x \sim p_r}\!\left[\|\nabla_x D_\phi(x)\|_2^2\right],$$

prevents the discriminator from developing infinite gradients orthogonal to the true data manifold when $p_\theta \to p_r$. This introduces negative real parts into the Jacobian eigenvalues near the Nash equilibrium, yielding **local asymptotic convergence**.

### 2.4 Kantorovich–Rubinstein Wasserstein-1 Game (WGAN-GP)

Because $\mathrm{JS}(p_r \| p_\theta)$ saturates at $\log 2$ for disjoint supports, Arjovsky et al. (2017) replace it with the **Wasserstein-1 (Earth Mover's) distance**, which remains continuous and almost-everywhere differentiable under low-dimensional manifold support. By **Kantorovich–Rubinstein duality**:

$$W_1(p_r, p_\theta) = \sup_{\|D\|_L \le 1} \left( \mathbb{E}_{x \sim p_r}[D(x)] - \mathbb{E}_{x \sim p_\theta}[D(x)] \right).$$

Following Gulrajani et al. (2017), we enforce the 1-Lipschitz constraint softly via a gradient penalty along straight-line interpolates $\hat{x} = \alpha x + (1 - \alpha) \tilde{x}$, $\alpha \sim \mathcal{U}(0, 1)$:

$$\mathcal{L}_D^{\text{WGAN-GP}}(\phi; \theta) = \mathbb{E}_{\tilde{x} \sim p_\theta}[D_\phi(\tilde{x})] - \mathbb{E}_{x \sim p_r}[D_\phi(x)] + \lambda\,\mathbb{E}_{\hat{x}}\!\left[\bigl(\|\nabla_{\hat{x}} D_\phi(\hat{x})\|_2 - 1\bigr)^2\right].$$

Unlike simultaneous Nash play, updating the critic $n_c > 1$ times per generator update casts WGAN-GP as an approximate **Stackelberg game** where the **leader** ($G_\theta$) anticipates the **follower's** ($D_\phi$) best response $\phi^*(\theta) \approx \arg\max_\phi V(\theta, \phi)$.

### 2.5 Continuous-Time Jacobian & Discrete Update Stability

For any two-player game with simultaneous gradient vector field $v(z) = (\nabla_x \mathcal{L}(x, y), -\nabla_y \mathcal{L}(x, y))$, the Jacobian $J = \nabla v$ decomposes uniquely into a **symmetric (potential/contractive)** part $S$ and a **skew-symmetric (Hamiltonian/rotational)** part $Q$:

$$J = S + Q, \qquad S = \tfrac{1}{2}(J + J^\top), \qquad Q = \tfrac{1}{2}(J - J^\top).$$

For the canonical **bilinear zero-sum game** $\min_x \max_y \, x^\top A y$, we have $S = 0$ and purely imaginary continuous-time eigenvalues $\lambda(J) = \pm i \sigma_k(A)$. Under discrete-time iteration $z_{t+1} = M z_t$, convergence to the unique Nash equilibrium $z^* = (0, 0)$ is governed strictly by the **spectral radius** $\rho(M) = \max_j |\lambda_j(M)|$:

| Update Rule | Discrete Iteration | Eigenvalue Mechanism |
| :--- | :--- | :--- |
| **SimGDA** | $z_{t+1} = (I - \eta J) z_t$ | $|\lambda| = \sqrt{1 + \eta^2 \sigma^2} > 1$ (**always diverges**) |
| **AltGDA** | $x_{t+1} = x_t - \eta A y_t,\; y_{t+1} = y_t + \eta A^\top x_{t+1}$ | $|\lambda| = 1$ (**Hamiltonian orbit**, no contraction) |
| **Extragradient (EG)** | $z_{t+1} = (I - \eta J + \eta^2 J^2) z_t$ | $|\lambda| = \sqrt{1 - \eta^2\sigma^2 + \eta^4\sigma^4} < 1$ (**contracts**) |
| **OGDA** | $z_{t+1} = z_t - 2\eta J z_t + \eta J z_{t-1}$ | Negative-momentum damping pushes $\rho(M) < 1$ (**contracts**) |
| **ConsensusOpt (CO)** | $z_{t+1} = \bigl(I - \eta(J + \gamma J^\top J)\bigr) z_t$ | Adds positive-definite damping $\gamma J^\top J$ (**fast contraction**) |

---

## 3. Methodology

### 3.1 Experimental Pipeline

The repository (`src/`) separates analytical dynamics, datasets, model architectures, game objectives, evaluation metrics, and visualization into modular, unit-tested Python code:

1. **Experiment 1 — Analytical Bilinear Game ([`scripts/run_bilinear_exp.py`](scripts/run_bilinear_exp.py)):**  
   4D bilinear game ($A = \operatorname{diag}(1.0, 1.5)$), initialization $x_0 = [1.5, -1.0]^\top$, $y_0 = [1.2, 1.4]^\top$, step size $\eta = 0.20$, CO damping $\gamma = 0.50$, $T = 250$ iterations. We verify $J = S + Q$ numerically and compute exact discrete eigenvalues $\lambda(M)$ and trajectories.

2. **Experiment 2 — 2D 8-Gaussian Ring ([`scripts/run_mog_exp.py`](scripts/run_mog_exp.py)):**  
   8 isotropic Gaussians ($\sigma = 0.06$) spaced uniformly on a circle of radius $R = 2.0$ ($16{,}000$ samples, batch size $256$, latent dim $16$, 3-layer LeakyReLU MLPs of width $128$, $1{,}200$ steps, Adam $\text{lr} = 5\times 10^{-4}$). Regularizers: $\lambda_{\text{GP}} = 1.0$, $\gamma_{R_1} = 0.5$, $n_c = 3$ for WGAN-GP.

3. **Experiment 3 — 28×28 Multi-Modal Imaging ([`scripts/run_imaging_exp.py`](scripts/run_imaging_exp.py)):**  
   Offline deterministic dataset `synth_shapes` containing $K = 8$ balanced anti-aliased geometric glyph classes (`circle`, `square`, `triangle`, `diamond`, `plus`, `cross_x`, `ring`, `bars`) rendered at $3\times$ supersampling and downsampled via Lanczos filtering to $28\times 28$ with random shift ($\pm 7\%$), rotation ($\pm 0.18\,\text{rad}$), scale, stroke thickness, and Gaussian noise ($\sigma = 0.03$), normalized to $[-1, 1]$. (An optional `--dataset mnist` loader is also included in [`src/data.py`](src/data.py).)
   - **Generator:** Compact DCGAN (`Linear -> 7×7 -> ConvTranspose2d -> 14×14 -> ConvTranspose2d -> 28×28 -> Tanh`, `base_channels=28`, latent dim `32`).
   - **Discriminator/Critic:** 3-layer strided Conv2d + LeakyReLU (deliberately **omitting BatchNorm** so per-sample gradient penalties in WGAN-GP and $R_1$ remain mathematically exact), `base_channels=16`.
   - **Training:** 3 random seeds (`42, 123, 2025`), $600$ generator iterations, batch size $64$, Adam $\text{lr} = 9\times 10^{-4}$ ($\beta = (0.5, 0.9)$ for WGAN-GP; $(0.5, 0.999)$ for JS variants), $\lambda_{\text{GP}} = 10.0$, $\gamma_{R_1} = 0.5$, $n_c = 3$ for WGAN-GP.
   - **Stackelberg Ablation:** WGAN-GP evaluated across $n_c \in \{1, 3, 5\}$ for $450$ steps (seed `42`).

![Representative real samples from synth_shapes](results/figures/fig3_real_dataset_samples.png)

*Figure 3: Representative real 28×28 samples across the 8 balanced geometric modes of `synth_shapes`. A lightweight CNN mode classifier achieves **99.83%** held-out test accuracy on this dataset.*

### 3.2 Quantitative & Game-Theoretic Metrics

All metrics are implemented in [`src/metrics.py`](src/metrics.py) and logged to `results/metrics/`:

- **Fréchet Feature Distance (FFD ↓):** Exact Fréchet distance between multivariate Gaussian fits to real and generated penultimate embeddings of `ShapeModeClassifier` (test accuracy **99.83%**):
  $$\mathrm{FFD} = \|\mu_r - \mu_g\|_2^2 + \mathrm{Tr}\!\left(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\right).$$
- **Inception-style Score (IS ↑):** $\exp\!\left(\mathbb{E}_{x \sim p_g}[D_{\mathrm{KL}}(p(y|x) \| p(y))]\right)$, capturing both sharpness and diversity (bounded above by $K = 8$).
- **Mode Coverage & Mode KL Divergence (↓):** Fraction of modes receiving $\ge 1\%$ probability mass (or $\ge 0.5\%$ for 2D MoG), and $D_{\mathrm{KL}}(\hat{p}(c) \| u)$ against uniform target $u_c = 1/K$.
- **Entropy Ratio (↑):** $H(\hat{p}) / \log K \in [0, 1]$ (1.0 = perfectly balanced modes).
- **Sliced Wasserstein-1 (SWD ↓) & RBF-MMD² (↓):** Distribution distances for 2D point clouds.
- **Empirical Input-Space Lipschitz Norm:** $\mathbb{E}_{\hat{x}}[\|\nabla_{\hat{x}} D(\hat{x})\|_2]$ along real–fake interpolates (target $\approx 1.0$ for WGAN-GP).
- **Local Nash Exploitability Proxy (↓, game-scaled):** Freezes $G$ and ascends a cloned $D$ for $k$ probe steps to measure $\Delta_D = \max(0, V(G, D_{\text{probe}}) - V(G, D))$; similarly freezes $D$ and descends a cloned $G$ for $\Delta_G$. The sum $\Delta_D + \Delta_G$ vanishes at an exact local Nash equilibrium. *Important caveat:* raw magnitudes are only directly comparable across games sharing the same payoff scale (JS payoffs are bounded in $(-\infty, 0]$ while $W_1$ critic payoffs are unbounded).
- **Nearest-Neighbor Pixel $L_2$ Distance:** Anti-memorization check measuring average distance from generated samples to their closest training exemplar.

---

## 4. Experiments and Results

### 4.1 Experiment 1: Analytical Bilinear Zero-Sum Game

Numerical Jacobian decomposition confirms $\|S\|_F = 0.0000$ and $\|Q\|_F = 2.5495$—a **purely Hamiltonian rotational field**. Table 1 reports exact discrete-time spectral radii and convergence behavior over $T = 250$ iterations.

| Optimizer | Spectral Radius $\rho(M)$ | Contractive? | Final $\|z_{250}\|_2$ | $\log_{10}(\|z_{250}\| / \|z_0\|)$ | Final Payoff $x^\top A y$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SimGDA** | `1.0440` | No | `8.203e+04` | `+4.50` | `-3.20e+09` |
| **AltGDA** | `1.0000` | No | `2.578e+00` | `-0.00` | `-0.322` |
| **Extragradient (EG)** | `0.9806` | Yes | `1.438e-02` | `-2.25` | `-3.78e-05` |
| **OGDA** | `0.9789` | Yes | `9.731e-03` | `-2.42` | `-2.50e-05` |
| **ConsensusOpt (CO)** | **`0.9220`** | **Yes** | **`2.890e-09`** | **`-8.95`** | **`-2.78e-18`** |

![Analytical Bilinear Zero-Sum Game Dynamics](results/figures/fig1_bilinear_dynamics.png)

*Figure 1: (a) Phase-space trajectories over the skew-symmetric gradient field; (b) log-scale distance to the Nash equilibrium $(0,0)$; (c) discrete update operator eigenvalues relative to the unit circle $|\lambda|=1$.*

**Key finding:** The unit-circle plot (panel c) provides the exact geometric reason standard GDA fails in adversarial training: `SimGDA` pushes every eigenvalue strictly **outside** $|\lambda| = 1$ (exponential spiral-out), `AltGDA` preserves the symplectic radius $|\lambda| = 1$ (persistent cycling without convergence), while `Extragradient`, `OGDA`, and `ConsensusOpt` pull eigenvalues strictly **inside** the unit disk. `ConsensusOpt` achieves nearly 9 orders of magnitude reduction in distance to equilibrium within 250 steps because $\gamma J^\top J$ adds direct isotropic contraction.

---

### 4.2 Experiment 2: 2D 8-Gaussian Ring Generative Game

Table 2 summarizes final equilibrium metrics after $1{,}200$ generator updates (`results/metrics/mog_summary.json`).

| Method | Modes (/8) | HQ Rate (%) | Mode KL (↓) | Entropy Ratio (↑) | SWD (↓) | MMD² (↓) | Lip Mean | Exploitability (↓) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla JS-GAN** | `8/8` | `33.2%` | `0.0951` | `0.954` | `0.1875` | `0.0240` | `16.38` | `0.4932` | `16.2` |
| **NS-GAN** | `6/8` | **`64.7%`** | `0.9138` | `0.561` | `0.9170` | `0.1780` | `10.92` | `0.1184` | `15.8` |
| **$R_1$-GAN** | **`8/8`** | `62.7%` | **`0.0029`** | **`0.999`** | **`0.0918`** | **`0.0092`** | `0.24` | **`0.0193`** | `19.3` |
| **WGAN-GP** ($n_c=3$) | **`8/8`** | `54.6%` | `0.0204` | `0.990` | `0.1056` | `0.0149` | **`1.06`** | `0.1452` | `55.9` |

![2D 8-Gaussian Ring Generative Game Comparison](results/figures/fig2_mog_ring_comparison.png)

*Figure 2: Final generated point clouds (top) and convergence trajectories for SWD, mode coverage, and local exploitability (bottom).*

**Key findings:**
- **NS-GAN exhibits textbook mode collapse:** Although its generated points concentrate tightly on the modes it keeps (high HQ rate `64.7%`—a classic illustration of why *precision alone* can hide mode collapse!), it completely drops the bottom and bottom-right modes (`6/8` modes), causing Mode KL to spike to **`0.9138`**, SWD to climb monotonically from `~0.30` up to **`0.9170`**, and MMD² to worsen by **19×** relative to $R_1$-GAN.
- **Vanilla JS-GAN fails to sharpen:** It preserves all 8 modes, but unregularized gradients explode ($\mathbb{E}[\|\nabla_x D\|] = 16.38$), leaving diffuse scatter between modes (`33.2%` HQ) and wildly oscillating exploitability (`0.08`–`0.79`).
- **$R_1$-GAN reaches a remarkably clean local Nash equilibrium:** It recovers all 8 modes by step 300 with near-uniform balance (`Mode KL = 0.0029`, `Entropy Ratio = 0.999`), lowest SWD (`0.0918`), lowest MMD² (`0.0092`), and **25.5× lower exploitability** (`0.0193`) than Vanilla JS-GAN—adding only ~3 seconds over unregularized training.
- **WGAN-GP tracks the 1-Lipschitz constraint tightly:** Empirical Lipschitz norm lands at **`1.06`** (vs. target `1.00`), achieving `8/8` modes, `Mode KL = 0.0204`, and steady monotonic improvement.

---

### 4.3 Experiment 3: 28×28 Multi-Modal Imaging Benchmark (3 Seeds)

Table 3 aggregates final metrics across 3 independent random seeds (`42, 123, 2025`, **mean ± std**, `results/metrics/imaging_summary.csv`).

| Method | FFD (↓) | IS (↑) | Modes (/8) | Mode KL (↓) | Entropy Ratio (↑) | Lip Mean | NN $L_2$ | Exploitability* | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla JS-GAN** | `96.07 ± 32.11` | `4.90 ± 0.18` | `8.0 ± 0.0` | `0.153 ± 0.030` | `0.926 ± 0.014` | `0.46 ± 0.18` | `11.94 ± 0.56` | `0.219 ± 0.059` | `44.3` |
| **NS-GAN** | `509.14 ± 440.51` | `3.96 ± 0.53` | `7.3 ± 0.9` | `0.388 ± 0.227` | `0.814 ± 0.109` | `0.57 ± 0.03` | `11.84 ± 0.46` | `0.241 ± 0.031` | `42.4` |
| **$R_1$-GAN** | `235.03 ± 65.06` | `4.40 ± 0.19` | `7.7 ± 0.5` | `0.220 ± 0.014` | `0.894 ± 0.007` | `0.37 ± 0.03` | `11.44 ± 0.12` | `0.221 ± 0.043` | `56.3` |
| **WGAN-GP** ($n_c=3$) | **`56.60 ± 10.45`** | **`5.26 ± 0.06`** | **`8.0 ± 0.0`** | **`0.107 ± 0.016`** | **`0.948 ± 0.008`** | **`1.10 ± 0.04`** | `11.19 ± 0.33` | `1.815 ± 0.135` | `113.2` |

*\*Note: Raw exploitability values reflect each game's payoff units—bounded JS logits vs. unbounded Wasserstein-1 critic scores—and should be compared within a game family rather than directly across JS and $W_1$ objectives.*

![28x28 Imaging Sample Quality Comparison](results/figures/fig4_imaging_samples_comparison.png)

*Figure 4: Side-by-side 6×6 mosaics of real `synth_shapes` images and generated samples (Seed 42). WGAN-GP produces the sharpest, most balanced glyphs across all 8 shape classes.*

![Multi-Seed Training Curves and Equilibrium Diagnostics](results/figures/fig5_imaging_training_curves.png)

*Figure 5: Multi-seed training curves (mean ± 1 std, 3 seeds) for (a) FFD, (b) Inception-style Score, (c) empirical input Lipschitz norm vs. the 1-Lipschitz target, and (d) game-scaled local exploitability.*

![Mode Balance Histograms](results/figures/fig6_mode_balance_histograms.png)

*Figure 6: Generated mode frequencies across the 8 shape classes versus the uniform target $1/8 = 0.125$ (mean ± std across 3 seeds).*

**Key findings:**
1. **WGAN-GP dominates image quality, diversity, and cross-seed reliability:** It achieves **`FFD = 56.60 ± 10.45`** (**9.0× lower** than NS-GAN, **4.2× lower** than $R_1$-GAN, **1.7× lower** than Vanilla JS-GAN), highest **IS (`5.26 ± 0.06`)**, lowest **Mode KL (`0.107 ± 0.016`)**, highest **Entropy Ratio (`0.948`)**, and perfect **8/8 mode coverage** on every seed—while holding the empirical input Lipschitz norm tightly around **`1.10 ± 0.04`**.
2. **NS-GAN suffers severe instability across seeds:** While seed 2025 achieved `FFD = 168.1`, seed 123 collapsed catastrophically (`FFD = 1131.1`, `6/8` modes, `KL = 0.708`). In Figure 6, `NS-GAN` heavily over-produces `circle` (`~33% ± 18%`) while nearly starving `bars` (`~1%`).
3. **$R_1$-GAN dramatically reduces NS-GAN's variance but faces a bias–speed trade-off:** Adding $R_1$ cuts `FFD` standard deviation by **6.8×** (`440.5 → 65.1`) and `Mode KL` standard deviation by **16×** (`0.227 → 0.014`). However, at only 600 steps, suppressing $\|\nabla_x D\|_2$ to `0.37` slightly slows feature sharpening compared to WGAN-GP.
4. **No pixel memorization:** Nearest-neighbor pixel $L_2$ distances to real training images stay between `11.19` and `11.94` (far above `0`), while intra-fake pixel diversity (`19.08–20.54`) remains healthy across all methods.

---

### 4.4 Experiment 3b: Stackelberg Approximation Ablation ($n_c \in \{1, 3, 5\}$)

To isolate how accurately solving the follower's inner maximization shapes the equilibrium, we vary WGAN-GP's critic-to-generator update ratio $n_c$ for $450$ generator steps (seed `42`, `results/metrics/imaging_summary.json`).

| Critic Ratio $n_c$ | FFD (↓) | IS (↑) | Modes (/8) | Mode KL (↓) | Entropy Ratio (↑) | Lip Mean | Lip Max | Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`n_c = 1`** (Simultaneous) | `364.52` | `3.79` | `7/8` | `0.449` | `0.784` | `1.00` | `1.16` | `40.7` |
| **`n_c = 3`** (Moderate Stackelberg) | `109.85` | `5.00` | `8/8` | `0.151` | `0.927` | `1.06` | `1.45` | `85.4` |
| **`n_c = 5`** (Strong Stackelberg) | **`62.68`** | **`5.34`** | **`8/8`** | **`0.095`** | **`0.954`** | `1.13` | `1.50` | `124.5` |

![WGAN-GP Critic-to-Generator Ratio Ablation](results/figures/fig7_ncritic_ablation.png)

*Figure 7: Monotonic gains in FFD and mode balance as WGAN-GP approaches a Stackelberg best-response hierarchy ($n_c = 1 \to 3 \to 5$), balanced against linear wall-clock compute cost.*

Moving from simultaneous updates ($n_c = 1$) to $n_c = 5$ produces a **5.8× reduction in FFD** (`364.52 → 62.68`), a **4.7× reduction in Mode KL** (`0.449 → 0.095`), and recovers the dropped 8th mode—directly demonstrating why a reliable Kantorovich–Rubinstein critic estimate is critical to informative generator gradients. The trade-off is a `3.06×` wall-clock cost (`40.7s → 124.5s`).

---

## 5. Discussion and Limitations

1. **Bridging Theory to Practice:**  
   In Experiment 2, $R_1$-GAN clearly outperformed WGAN-GP in Mode KL (`0.0029` vs. `0.0204`) and SWD (`0.0918` vs. `0.1056`), confirming Mescheder et al. (2018)'s local convergence guarantee when the critic has ample capacity and training steps. In the higher-dimensional 28×28 image benchmark with a tight 600-step CPU budget, **WGAN-GP won decisively** because its non-saturating Wasserstein-1 geometry and $n_c \ge 3$ Stackelberg updates provide strong, well-scaled gradients even early in training when $p_r$ and $p_\theta$ barely overlap.
2. **Payoff-Scale Sensitivity of Exploitability:**  
   Our diagnostic highlights a subtle trap in game-theoretic GAN evaluation: raw duality-gap proxies $\Delta_D + \Delta_G$ depend linearly on the payoff scale. Comparing `0.22` (JS-GAN) directly against `1.82` (WGAN-GP) would falsely suggest WGAN-GP is farther from equilibrium, even though its feature distribution is 9× closer to the target. Future extensions could normalize exploitability by empirical payoff variance or gradient magnitude.
3. **Dataset Scope & Compute Budget:**  
   `synth_shapes` allows exact offline reproducibility and 99.83% ground-truth mode auditing, but it is simpler than natural images (CIFAR-10 / CelebA). Longer training schedules (2,000+ steps) and spectral normalization / Optimistic Adam on `MNIST` (supported via `--dataset mnist`) represent natural next steps.
4. **Hardest Modes Reveal Inductive Bias:**  
   Across *all* methods in Figure 6, geometrically simpler convex shapes (`circle`, `triangle`, `plus`) are recovered more readily than thin or concave/composite shapes (`square`, `cross_x`, `bars`), indicating that convolutional discriminator capacity and generator upsampling bias shape equilibrium mass distribution.

---

## 6. Conclusion

This study demonstrates how rigorous game-theoretic modeling directly explains—and fixes—failure modes in generative imaging:

- **Spectral analysis** of bilinear games proves why simultaneous GDA diverges ($\rho = 1.044$) and alternating GDA orbits ($\rho = 1.000$), whereas Extragradient, OGDA, and Consensus Optimization contract strictly inside the unit disk.
- **Regularization and divergence geometry** govern mode collapse: non-saturating asymmetric play (`NS-GAN`) drops modes in both 2D (`6/8`, Mode KL `0.914`) and 28×28 images (`FFD = 509.1 ± 440.5`), whereas **$R_1$ regularization** restores near-exact equilibrium balance in 2D (`Mode KL = 0.0029`, **25.5× lower exploitability**) and cuts multi-seed imaging variance by **6.8×**.
- **Stackelberg best-response enforcement** in **WGAN-GP** delivers the strongest overall 28×28 imaging equilibrium (`FFD = 56.60 ± 10.45`, `IS = 5.26 ± 0.06`, `8/8` modes), improving monotonically by **5.8× in FFD** as $n_c$ increases from 1 to 5.

All code, configurations, unit tests, raw metrics, and figures are fully reproducible via `python scripts/run_all.py`.

---

## References

1. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). *Generative Adversarial Nets.* NeurIPS.
2. Arjovsky, M., Chintala, S., & Bottou, L. (2017). *Wasserstein Generative Adversarial Networks.* ICML.
3. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. C. (2017). *Improved Training of Wasserstein GANs.* NeurIPS.
4. Mescheder, L., Nowozin, S., & Geiger, A. (2017). *The Numerics of GANs.* NeurIPS.
5. Mescheder, L., Geiger, A., & Nowozin, S. (2018). *Which Training Methods for GANs do actually Converge?* ICML.
6. Daskalakis, C., Ilyas, A., Syrgkanis, V., & Zeng, H. (2018). *Training GANs with Optimism.* ICLR.
7. Korpelevich, G. M. (1976). *The Extragradient Method for Finding Saddle Points and Other Problems.* Ekonomika i Matematicheskie Metody, 12(4), 747–756.
