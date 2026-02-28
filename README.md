# MoCoGAN — Extended: 256×256 + Conditional SPADE Generation

An extended PyTorch implementation of **MoCoGAN** (Motion and Content Decomposed GAN for video generation), forked from [DLHacks/mocogan](https://github.com/DLHacks/mocogan.git).

> **Original paper:** Sergey Tulyakov, Ming-Yu Liu, Xiaodong Yang, Jan Kautz.  
> *MoCoGAN: Decomposing Motion and Content for Video Generation.* CVPR 2018.  
> [arXiv:1707.04993](https://arxiv.org/abs/1707.04993) · [Project Page](https://github.com/sergeytulyakov/mocogan)

---

## Motivation

This project is part of a research initiative on **synthetic aerial traffic video generation**, developed under the guidance of **Prof. Madhumita Paul**.

The input data consists of **aerial (bird's-eye view) footage of road intersections and corridors** — the kind captured by drones or fixed overhead cameras. The goal is to generate realistic synthetic versions of such videos to support downstream **traffic analysis** tasks: vehicle counting, density estimation, and — most importantly — **traffic flow analysis** (understanding how vehicles move collectively through a scene over time).

Collecting sufficient real aerial footage with ground-truth annotations is costly. Synthetic generation provides a scalable way to produce diverse, labelled data.

### Why MoCoGAN?

MoCoGAN's content/motion factorisation maps naturally onto the aerial traffic domain:

- **Content vector $z_C$** encodes the static scene — the road geometry, lane markings, background texture. In an aerial view this is largely fixed within a clip.
- **Motion vector $z_M^t$** (evolved frame-by-frame by the GRU) encodes vehicle movement — how the traffic flows across the scene over time.

This separation means the model can generate clips where the road layout stays consistent while the vehicle motion varies, which is exactly what is needed to synthesise diverse traffic flow scenarios over the same intersection.

### Why SPADE conditioning?

From an aerial perspective the road mask is a strong structural prior: vehicles appear *on* the road, their trajectories follow lane directions, and flow patterns are dictated by the intersection geometry.

The conditional variant (`train_spade.py`) accepts a **road segmentation mask** (a binary overhead mask marking drivable area) and injects it into the generator at every scale via [SPADE normalization](https://arxiv.org/abs/1903.07291). This means:

1. The generator knows *where the road is* spatially at every resolution, biasing vehicle synthesis onto drivable regions.
2. The spatially-adaptive $\gamma$ and $\beta$ maps steer motion to follow lane structure rather than appearing anywhere in the frame.
3. Both discriminators also receive the mask, so they penalise generated vehicles that appear off-road.

The result is a model that generates aerial traffic flow videos that are geometrically grounded in the road layout — useful for augmenting flow analysis datasets with controlled, varied traffic conditions.

---

## What Was Extended

| Feature | Original (DLHacks) | This Fork |
|---|---|---|
| Frame resolution | 96 × 96 | **256 × 256** |
| Clip length (T) | 16 frames | **20 frames** |
| Video I/O | `skvideo` | **OpenCV** (no ffmpeg dependency) |
| Generator | Plain BatchNorm | Plain BatchNorm **+ SPADE variant** |
| Conditioning | Unconditional | **Mask-conditioned (SPADE)** |

Two independent training modes are provided:

- **Standard MoCoGAN** (`train2.py` + `models.py`): unconditional video generation at 256×256.
- **Conditional MoCoGAN-SPADE** (`train_spade.py` + `spade_model.py`): mask-conditioned generation where a per-video segmentation mask guides the generator via [SPADE normalization](https://arxiv.org/abs/1903.07291).

---

## Repository Structure

```
mocogan/
├── models.py           # Standard discriminators, generator, GRU
├── spade_model.py      # SPADE-extended discriminators, Generator_I_SPADE, GRU
├── train2.py           # ✅ Standard MoCoGAN training (use this)
├── train_spade.py      # ✅ Conditional MoCoGAN-SPADE training
├── train.py            # ⚠️  Legacy script (requires skvideo — not recommended)
├── resize.py           # Preprocessing: resize raw videos → 256×256 MP4
├── requirements.txt
├── raw_data/           # Place original action videos here (gitignored)
│   └── random/
├── resized_data/       # Output of resize.py (gitignored)
├── resized_mask/       # Per-video segmentation masks for SPADE training (gitignored)
├── generated_videos/   # Saved sample videos during training (gitignored)
└── trained_models/     # Saved model checkpoints (gitignored)
```

---

## Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0
- OpenCV (`opencv-python`)
- NumPy ≥ 1.24

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Data Preparation

### 1. Get a video dataset

Place your raw videos (e.g. action clips from the [Weizmann Action Dataset](http://www.wisdom.weizmann.ac.il/~vision/SpaceTimeActions.html)) under `raw_data/`. Organise them in sub-folders by class:

```
raw_data/
├── run/
├── walk/
└── skip/
```

### 2. Resize to 256×256

```bash
python resize.py
```

This reads every video under `raw_data/`, resizes each frame to 256×256, and writes numbered MP4 files into `resized_data/`.

### 3. (SPADE only) Prepare segmentation masks

For `train_spade.py` you also need a **single grayscale PNG mask per video** placed in `resized_mask/`. The mask filename must match the video's base name (e.g. `resized_data/0.mp4` → `resized_mask/0.png`). The mask encodes the foreground/background segmentation and is used to spatially condition the generator via SPADE.

---

## Training

### Standard MoCoGAN (unconditional)

```bash
python train2.py --cuda 0 --batch-size 16 --niter 120000
```

| Argument | Default | Description |
|---|---|---|
| `--cuda` | `1` | GPU index; use `-1` for CPU |
| `--ngpu` | `1` | Number of GPUs |
| `--batch-size` | `16` | Mini-batch size |
| `--niter` | `120000` | Training iterations |
| `--pre-train` | `-1` | Set `1` to resume from saved checkpoints |

- A sample MP4 is saved to `generated_videos/` every 1 000 iterations.
- Model checkpoints are saved to `trained_models/` every 10 000 iterations.

### Conditional MoCoGAN-SPADE (mask-conditioned)

```bash
python train_spade.py --cuda 0 --batch-size 16 --niter 120000
```

Same arguments as above. Additionally:

- Both generated frames (`generated_videos/`) and the corresponding mask sequences (`generated_masks/`) are saved every 1 000 iterations.
- The discriminators receive the mask as an extra input channel, so the model learns to respect the spatial conditioning.

---

## Architecture Overview

### Standard models (`models.py`)

| Module | Role |
|---|---|
| `GRU` | Motion encoder — maps a random seed to a T-frame motion trajectory $\{z_M^t\}$ |
| `Generator_I` | Image generator — maps $(z_M^t \| z_C)$ to a 256×256 RGB frame |
| `Discriminator_I` | Image-level realism discriminator (PatchGAN-style) |
| `Discriminator_V` | Video-level temporal coherence discriminator (3-D conv) |

The latent space factorises as $z = [z_C \| z_M^t]$ where:
- $z_C \in \mathbb{R}^{50}$ — **content** vector, constant across all frames of a clip.
- $z_M^t \in \mathbb{R}^{10}$ — **motion** vector, evolves frame-by-frame via the GRU.

### SPADE models (`spade_model.py`)

Extends the standard models with **Spatially-Adaptive Denormalization (SPADE)**:

- `Generator_I_SPADE` replaces BatchNorm layers with `SPADEResBlock` modules. Each block normalises features and re-modulates them with learned $\gamma, \beta$ maps computed from the segmentation mask.
- Both discriminators accept the mask as an additional input channel, enabling mask-aware adversarial training.

---

## References

- Tulyakov et al., *MoCoGAN: Decomposing Motion and Content for Video Generation*, CVPR 2018. [arXiv:1707.04993](https://arxiv.org/abs/1707.04993)
- Park et al., *Semantic Image Synthesis with Spatially-Adaptive Normalization*, CVPR 2019. [arXiv:1903.07291](https://arxiv.org/abs/1903.07291)
- Original DLHacks implementation: https://github.com/DLHacks/mocogan
- Weizmann Action Dataset: http://www.wisdom.weizmann.ac.il/~vision/SpaceTimeActions.html

