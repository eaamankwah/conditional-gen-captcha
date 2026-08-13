# Synthetic Handwriting Generation for CAPTCHA Systems

**A comparative implementation of a Conditional GAN and a Conditional Diffusion Model for generating MNIST-style handwritten digits, with a downstream multi-digit CAPTCHA compositor.**

This repository trains two independent conditional generative models — a **Conditional GAN (cGAN)** and a **Conditional Diffusion Model** — to synthesize label-controlled handwritten digit images, evaluates both with FID and downstream-classifier utility, and composes the results into working multi-character CAPTCHA challenges.

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Key Features](#key-features)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Dataset](#dataset)
7. [The CAPTCHA System](#the-captcha-system)
8. [cGAN vs. Diffusion — Design Trade-offs](#cgan-vs-diffusion--design-trade-offs)
9. [Evaluation Methodology](#evaluation-methodology)
10. [Installation](#installation)
11. [Usage](#usage)
12. [Runtime Expectations](#runtime-expectations)
13. [Limitations](#limitations)
14. [Future Work](#future-work)
15. [References](#references)

---

## Overview

CAPTCHA systems rely on visual challenges — classically, distorted handwritten characters — that are easy for humans but hard for automated solvers. Sourcing enough diverse, real handwriting samples to keep such a challenge set fresh is slow, costly, and privacy-sensitive. This project addresses that with a **conditional generative pipeline**: given a target digit label, it synthesizes a new, plausible handwritten image on demand, using either of two trained generative models, and composes several such digits into a single CAPTCHA image.

The project is delivered as four sequential Jupyter notebooks backed by a reusable Python package, plus a standalone CAPTCHA-generation script:

| Stage | Notebook / Script | Purpose |
|---|---|---|
| 00 | `00_data_preparation.ipynb` | Load, normalize, and visualize MNIST |
| 01 | `01_cGAN_training.ipynb` | Train the Conditional GAN + latent-space-walk standout |
| 02 | `02_diffusion_training.ipynb` | Train the Conditional Diffusion U-Net (linear & cosine schedules) |
| 03 | `03_evaluation.ipynb` | FID, downstream classifier, CAPTCHA demo, timestep sweep |
| — | `generate_captcha.py` | Standalone multi-digit CAPTCHA generator (CLI or import) |

Both models are trained and evaluated under a **shared harness** — the same checkpointing utility, the same visualization helpers, and the same metrics module — so the comparison between them is apples-to-apples rather than an artifact of inconsistent evaluation code.

---

## Problem Statement

Deep learning-based OCR has made static, finite CAPTCHA challenge pools increasingly easy to defeat: once an adversary trains a classifier against a fixed set of challenge images, that set is compromised for every user until refreshed. This project frames the fix as a **conditional generative modeling problem** — synthesize an effectively unlimited supply of novel, label-controllable handwritten digits that are diverse enough to resist template matching or classifier overfitting, while remaining legible to genuine human users. Two dominant generative families are capable of this — GANs and diffusion models — and this project builds, trains, and rigorously compares both, then uses the better-performing model (by FID) to drive an actual multi-digit CAPTCHA compositor.

---

## Key Features

Core deliverable:
- ✅ Conditional GAN with label-conditioned Generator and Discriminator, trained under the adversarial BCE minimax objective
- ✅ Conditional Diffusion Model (U-Net) with timestep + label conditioning, trained via noise-prediction MSE loss
- ✅ Shared FID + downstream-classifier evaluation harness
- ✅ Per-network checkpointing (fixed a starter-code bug where the Generator and Discriminator silently overwrote each other's checkpoint file)

Standout extensions:
- 🌟 **Latent Space Exploration** — interpolates between two noise vectors at a fixed class label to visualize the cGAN's learned manifold
- 🌟 **Cosine Noise Schedule** — trains a second diffusion model under a cosine β-schedule (Nichol & Dhariwal) and benchmarks it against the standard linear schedule
- 🌟 **Multi-Digit CAPTCHA Generator** — `generate_captcha.py` turns any digit string into a composite, jittered CAPTCHA image using the best-performing trained model
- 🌟 **Hyperparameter Analysis** — sweeps the number of diffusion sampling timesteps (T) and plots the resulting FID / generation-time trade-off

---

## Architecture

Both models are conditional — each accepts a class label alongside its primary input — but implement that conditioning very differently. The diagram below shows the full data-science flow implemented across the four notebooks, from raw MNIST through both training paths to evaluation, the standout extensions, and the final deliverables. Each stage is a distinctly colored node group.

```mermaid
flowchart TD
    subgraph DATA["00 · Data Preparation"]
        direction TB
        A1["Download MNIST<br/>60k train / 10k test"]
        A2["Normalize to [-1, 1]"]
        A3["Visualize Sample Batch"]
        A1 --> A2 --> A3
    end

    subgraph CGAN["01 · Conditional GAN Training"]
        direction TB
        B1["Generator<br/>G(z, y) → image"]
        B2["Discriminator<br/>D(img, y) → real/fake"]
        B3["Adversarial BCE Loss"]
        B4["Checkpoint G & D<br/>every 10 epochs + final"]
        B1 --> B3
        B2 --> B3
        B3 --> B4
    end

    subgraph DIFF["02 · Conditional Diffusion Training"]
        direction TB
        C1["Forward Noising<br/>q-sample, random t"]
        C2["Conditional U-Net<br/>predicts noise ε̂"]
        C3["MSE Noise Loss"]
        C4["Linear β Schedule"]
        C5["Cosine β Schedule"]
        C6["Checkpoint U-Net(s)<br/>every 5 epochs + final"]
        C1 --> C2 --> C3 --> C6
        C4 -.-> C1
        C5 -.-> C1
    end

    subgraph EVAL["03 · Evaluation"]
        direction TB
        D1["Load Final Checkpoints"]
        D2["Generate Bulk Samples<br/>N per class"]
        D3["Compute FID<br/>Inception-v3"]
        D4["Train CNN Classifier<br/>synthetic data only"]
        D5["Test on Real MNIST"]
        D1 --> D2 --> D3
        D2 --> D4 --> D5
    end

    subgraph STANDOUT["Standout Extensions"]
        direction TB
        E1["Latent Space Walk<br/>cGAN"]
        E2["Cosine vs Linear<br/>FID Comparison"]
        E3["Multi-Digit CAPTCHA<br/>Generator"]
        E4["FID vs Sampling<br/>Timesteps Sweep"]
    end

    subgraph OUTPUT["Deliverables"]
        direction TB
        F1["Composite CAPTCHA Image"]
        F2["Evaluation Report & Charts"]
    end

    A3 --> B1
    A3 --> C1
    B4 --> D1
    C6 --> D1
    B1 -.-> E1
    C4 -.-> E2
    C5 -.-> E2
    D3 --> E3
    D3 --> E4
    E3 --> F1
    D3 --> F2
    D5 --> F2

    classDef dataStyle fill:#DCE6F5,stroke:#1B2A4A,stroke-width:2px,color:#1B2A4A
    classDef cganStyle fill:#FCE4CC,stroke:#B85C15,stroke-width:2px,color:#7A3D0E
    classDef diffStyle fill:#D8F0EA,stroke:#1F6B58,stroke-width:2px,color:#134539
    classDef evalStyle fill:#E6DDF2,stroke:#5B3E96,stroke-width:2px,color:#3B2764
    classDef standoutStyle fill:#FBD9E8,stroke:#B23A73,stroke-width:2px,color:#7A2650
    classDef outputStyle fill:#FCEFC7,stroke:#A9821B,stroke-width:2px,color:#6B5410

    class A1,A2,A3 dataStyle
    class B1,B2,B3,B4 cganStyle
    class C1,C2,C3,C4,C5,C6 diffStyle
    class D1,D2,D3,D4,D5 evalStyle
    class E1,E2,E3,E4 standoutStyle
    class F1,F2 outputStyle

    style DATA fill:#EEF3FC,stroke:#1B2A4A,stroke-width:2px
    style CGAN fill:#FFF3E8,stroke:#B85C15,stroke-width:2px
    style DIFF fill:#EAF9F5,stroke:#1F6B58,stroke-width:2px
    style EVAL fill:#F2EEFA,stroke:#5B3E96,stroke-width:2px
    style STANDOUT fill:#FDEEF4,stroke:#B23A73,stroke-width:2px
    style OUTPUT fill:#FEF8E4,stroke:#A9821B,stroke-width:2px
```

> Rendered automatically by GitHub / any Mermaid-compatible Markdown viewer. Blue = data prep, orange = cGAN, teal = diffusion, purple = evaluation, pink = standout extensions, gold = final deliverables.

### 5.1 Conditional GAN

| Component | Detail |
|---|---|
| Generator input | 100-dim noise `z` concatenated with a learned label embedding |
| Generator body | FC 128 → 256 → 512, BatchNorm, LeakyReLU |
| Generator output | FC → 784, `Tanh`, reshaped to 1×28×28 |
| Discriminator input | Flattened image concatenated with the same label embedding |
| Discriminator body | FC 512 → 256, LeakyReLU |
| Discriminator output | FC → 1, `Sigmoid` |
| Loss | Binary Cross-Entropy (standard GAN minimax objective) |
| Optimizer | Adam (separate optimizers for G and D) |

### 5.2 Conditional Diffusion Model

| Component | Detail |
|---|---|
| Backbone | Compact U-Net (`ConditionalUNet`) on 28×28 single-channel images |
| Conditioning | Sinusoidal timestep embedding + learned label embedding, injected into every residual block |
| Encoder | 64 → 128 → 256 channels, 28×28 → 14×14 → 7×7 |
| Bottleneck | 256-channel residual block at 7×7 |
| Decoder | 256 → 128 → 64 channels with skip connections from the encoder |
| Output | Conv projection to a single-channel predicted noise tensor, same shape as input |
| Noise schedules | `linear_beta_schedule` (Ho et al., 2020) and `cosine_beta_schedule` (Nichol & Dhariwal, 2021) |
| Loss | MSE between predicted and actual injected noise |
| Sampling | Iterative reverse denoising, `t = T → 0` (200 steps by default) |

---

## Project Structure

```text
project/
├── requirements.txt
├── README.md
└── starter/
    ├── 00_data_preparation.ipynb
    ├── 01_cGAN_training.ipynb
    ├── 02_diffusion_training.ipynb
    ├── 03_evaluation.ipynb
    ├── generate_captcha.py          # Standout 3: multi-digit CAPTCHA CLI/script
    ├── data_utils/
    │   └── dataloader.py
    ├── model/
    │   ├── cgan.py
    │   └── diffusion.py
    ├── training/
    │   ├── train_cgan.py
    │   └── train_diffusion.py
    └── utils/
        ├── checkpoint.py
        ├── metrics.py                # FID + downstream classifier helpers
        └── visualize.py
```

Running any notebook or script creates `../data` (MNIST cache) and `../checkpoints` (saved model weights) as siblings of `starter/`.

---

## Dataset

Both models train on **MNIST**: 70,000 grayscale 28×28 handwritten digit images (60,000 train / 10,000 test), roughly class-balanced across digits 0–9. MNIST was chosen for its well-understood benchmark status, its small compute footprint (making CPU-only training feasible for this project), and its direct label-per-image structure, which maps cleanly onto class-conditional generation.

- **Transform:** `ToTensor()` → `Normalize((0.5,), (0.5,))`, mapping pixel intensities to `[-1, 1]` to match the cGAN Generator's `Tanh` output and the diffusion model's zero-centered noising assumptions.
- **No training-time augmentation** is applied — this keeps the FID/classifier evaluation measuring model-introduced diversity rather than transform-introduced diversity. Randomized perturbation (rotation/translation) is instead applied downstream, at CAPTCHA-composition time.
- **Held-out test split** (10,000 images) supplies both the real-image reference distribution for FID and the ground-truth set for scoring the downstream classifier.

---

## The CAPTCHA System

`generate_captcha.py` turns a digit string into a composite CAPTCHA image:

```bash
python generate_captcha.py --digits 0472 --model diffusion --out captcha.png
```

**Pipeline:**
1. Parse the string into individual digit labels.
2. Generate one conditionally-sampled image per digit from the chosen model's checkpoint.
3. Apply an independent random rotation (±12°) and pixel-level translation to each digit.
4. Stitch the perturbed digits side by side, with consistent padding, into one grayscale PNG.

This mirrors how real character-based CAPTCHAs are built: characters generated/sourced independently, then assembled with positional and rotational noise to defeat naive per-character template matching while staying legible to people. In `03_evaluation.ipynb`, the demo automatically defers to whichever model scored the lower (better) FID that run — so improvements to either model propagate into the CAPTCHA output without manual re-wiring.

---

## cGAN vs. Diffusion — Design Trade-offs

| Dimension | Conditional GAN | Conditional Diffusion |
|---|---|---|
| Training objective | Implicit, adversarial (minimax game) | Explicit regression (noise MSE) |
| Training stability | Can oscillate; prone to mode collapse | Generally stable; no adversarial dynamics |
| Sample diversity | Risk of collapsing to a few modes per class | Strong mode coverage by construction |
| Inference cost | **1 forward pass** per sample | **~200 sequential forward passes** per sample (default) |
| Training cost | Low (small fully-connected nets) | Higher (convolutional U-Net, many steps) |
| Best suited for | High-throughput, low-latency generation | Higher-fidelity, offline/batch generation |

There is no single winner: a production system could reasonably route high-volume, low-stakes CAPTCHA requests to the cGAN and higher-security requests to the diffusion model — exactly the FID-driven model-selection logic built into `generate_captcha.py`'s use in the evaluation notebook.

---

## Evaluation Methodology

Every model is scored on two complementary axes:

1. **Frechet Inception Distance (FID)** — via `torchmetrics`' Inception-v3-based `FrechetInceptionDistance`, comparing a bulk synthetic sample set against a held-out real MNIST reference set. Lower is better. Sample-set size is a tunable parameter (`N_PER_CLASS`) rather than hard-coded, since comparing distributions on a handful of images produces a statistically meaningless score.
2. **Downstream classifier utility** — a small CNN (`utils/metrics.SimpleCNN`) is trained **exclusively on synthetic images** and tested on the real MNIST test set. This measures whether generated digits are not just visually plausible but structurally correct enough to teach genuine class boundaries.

`03_evaluation.ipynb` also runs the **Standout 4** hyperparameter sweep (FID vs. number of diffusion sampling timesteps) to quantify the realism/speed trade-off directly.

---

## Installation

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install PyTorch first, matching your CUDA version / CPU
# (pick the right command from https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # or /cpu

pip install -r requirements.txt
```

`torch-fidelity` is required by `torchmetrics`'s FID metric — it's in `requirements.txt`, but easy to miss since the failure only surfaces the first time FID is computed.

---

## Usage

Launch Jupyter **from inside `starter/`** — the notebooks use relative imports (`model.cgan`, `utils.checkpoint`, …) and relative paths (`../data`, `../checkpoints`):

```bash
cd project/starter
jupyter notebook      # or: jupyter lab
```

Run the notebooks in order:

1. **`00_data_preparation.ipynb`** — downloads MNIST and visualizes samples.
2. **`01_cGAN_training.ipynb`** — trains the cGAN, saves `cgan_generator_epochfinal.pt` / `cgan_discriminator_epochfinal.pt`, runs the latent-space-walk standout.
3. **`02_diffusion_training.ipynb`** — trains the diffusion model, saves `diffusion_unet_epochfinal.pt`, then trains a second cosine-schedule model (`diffusion_unet_cosine_epochfinal.pt`) for the standout comparison.
4. **`03_evaluation.ipynb`** — loads both checkpoints, computes FID, trains/evaluates the downstream classifier, and runs the CAPTCHA + hyperparameter-sweep standouts.

Once checkpoints exist, the CAPTCHA generator also runs standalone:

```bash
python generate_captcha.py --digits 0472 --model diffusion --out captcha.png
```

---

## Runtime Expectations

The diffusion notebook is by far the dominant cost, since it trains **two** full diffusion models (linear + cosine schedule) at 200 timesteps each. On a typical 4–8 core CPU:

| Stage | Approx. time |
|---|---|
| 00 — Data prep | 1–2 min |
| 01 — cGAN (50 epochs) | 15–40 min |
| 02 — Diffusion (40 epochs × 2 models) | **4–8 hours** |
| 03 — Evaluation (bulk sampling + FID × ~7 + classifier) | 30–60 min |
| **Total** | **~5–10 hours** |

To shrink this: reduce diffusion `epochs` (e.g. 40 → 12–15), reduce `timesteps` (200 → 100), train the cosine-schedule standout for fewer epochs than the primary model, lower `N_PER_CLASS` in the evaluation notebook, or use a GPU (brings the full pipeline to well under an hour).

---

## Limitations

- **MNIST is a simplified proxy** for real CAPTCHA imagery — centered, cropped, clean-background digits, without the clutter, overlap, or warping of production CAPTCHAs.
- **FID's Inception-v3 backbone** is trained on natural color photographs, not small grayscale digits — useful as a *relative* comparison between models trained on the same data, less so as a calibrated absolute score.
- **CPU training is slow**, particularly for the diffusion model trained twice (see Runtime Expectations above), which limits how many configurations can be explored.
- **The downstream classifier is intentionally simple**, chosen for fast iteration rather than to represent a sophisticated real-world CAPTCHA-solving adversary (e.g., a modern transformer-based OCR model).
- **The CAPTCHA compositor is minimal by design** — independent digit generation plus rotation/translation/stitching, without character overlap, curved baselines, or background texture found in commercial CAPTCHAs.

---

## Future Work

- Train on distorted/augmented digit data (or extend to EMNIST/full alphanumerics) to better match production CAPTCHA conditions.
- Adopt fast diffusion samplers (DDIM, consistency models) to cut the ~200-step sampling cost for real-time serving.
- Add classifier-free guidance to tune conditioning strength/legibility at sampling time.
- Stabilize the GAN further with spectral normalization, gradient penalty (WGAN-GP), or self-attention layers.
- Run a rigorous adversarial evaluation: train modern OCR/segmentation-based solvers against generated CAPTCHAs and measure actual solve rate.
- Run a human-subjects legibility study to tune the human-vs-bot difficulty trade-off empirically.

---

## References

- Goodfellow, I. et al. (2014). *Generative Adversarial Networks.* NeurIPS.
- Mirza, M., & Osindero, S. (2014). *Conditional Generative Adversarial Nets.* arXiv:1411.1784.
- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS.
- Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models.* ICML.
- Dhariwal, P., & Nichol, A. (2021). *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS.
- Heusel, M. et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS. (FID)
- Szegedy, C. et al. (2016). *Rethinking the Inception Architecture for Computer Vision.* CVPR.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit Models.* ICLR.
- LeCun, Y. et al. (1998). *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE, 86(11).
- von Ahn, L. et al. (2003). *CAPTCHA: Using Hard AI Problems for Security.* EUROCRYPT.
- Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR.

---

*Full narrative report — Executive Summary, Value Statement, and detailed analysis — is available in `captcha_generative_models_report.pdf`.*
