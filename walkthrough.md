# Walkthrough — Diffusion Model from Scratch

## What Was Built

A complete **Denoising Diffusion Probabilistic Model (DDPM)** in PyTorch with emphasis on clean, readable architecture over raw performance.

## Project Structure

```
quantum-apollo/
├── pyproject.toml
├── README.md
├── config/
│   └── default.yaml           ← All hyperparameters
├── diffusion/
│   ├── __init__.py
│   ├── config.py              ← Typed dataclass config
│   ├── noise_scheduler.py     ← Forward/reverse diffusion math
│   ├── unet/
│   │   ├── __init__.py
│   │   ├── blocks.py          ← ResBlock, Attention, Down/Up
│   │   └── model.py           ← Full UNet assembly
│   ├── dataset.py             ← MNIST/CIFAR-10 loader
│   ├── trainer.py             ← Training loop
│   └── sampler.py             ← Image generation
├── scripts/
│   ├── train.py               ← Training entry point
│   └── sample.py              ← Sampling entry point
└── tests/
    └── test_smoke.py          ← 6 smoke tests
```

## Key Architecture Decisions

| Decision | Rationale |
|---|---|
| **YAML + frozen dataclasses** | Single source of truth, typed & IDE-friendly |
| **UNet as sub-package** | [blocks.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/unet/blocks.py) (5 small classes) + [model.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/unet/model.py) (assembly) keeps files short |
| **Flat `input_blocks`/`output_blocks`** | OpenAI-style flat lists make skip-connection math correct by construction |
| **`init_conv` output as skip #0** | Gives every decoder level exactly `n_res + 1` blocks — clean symmetry |
| **Registered buffers** in NoiseScheduler | Schedule tensors auto-move with `.to(device)` |
| **Pure DDPM** | No DDIM / classifier-free guidance — clean baseline first |

## Test Results

All **6 smoke tests pass**:

| Test | Status |
|---|---|
| `TestConfig::test_load_default` | ✅ |
| `TestConfig::test_resolve_device` | ✅ |
| `TestNoiseScheduler::test_add_noise_shape` | ✅ |
| `TestNoiseScheduler::test_step_shape` | ✅ |
| `TestUNet::test_forward_shape` | ✅ |
| `TestTrainingStep::test_one_step_finite_loss` | ✅ |

## How to Use

```bash
# Install deps
pip install torch torchvision pyyaml tqdm pillow

# Train
python scripts/train.py

# Generate samples (after training)
python scripts/sample.py --checkpoint checkpoints/ddpm_epoch_0010.pt

# Run tests
python -m pytest tests/test_smoke.py -v
```
