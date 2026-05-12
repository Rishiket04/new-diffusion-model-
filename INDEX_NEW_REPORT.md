# Text-Conditioned Diffusion Model with Hybrid Noise — Project Report Index

**Project:** `diffusion-from-scratch` v0.1.0
**Date:** May 2026

---

## Table of Contents

1. **Introduction**
   - 1.1 Background & Motivation
   - 1.2 Problem Statement
   - 1.3 Objectives
   - 1.4 Scope of the Project

2. **Literature Review**
   - 2.1 Generative Models Overview (GANs, VAEs, Flow-based)
   - 2.2 Denoising Diffusion Probabilistic Models (DDPM)
   - 2.3 Text-to-Image Generation
   - 2.4 CLIP and Vision-Language Models
   - 2.5 Classifier-Free Guidance
   - 2.6 Frequency-Domain Noise in Generative Models

3. **Mathematical Foundation**
   - 3.1 Forward Diffusion Process — q(x_t | x_0)
   - 3.2 Reverse Denoising Process — p(x_{t-1} | x_t)
   - 3.3 Noise Schedules (Linear & Cosine)
   - 3.4 Training Objective (ε-Prediction & MSE Loss)
   - 3.5 Reparameterisation Trick
   - 3.6 Classifier-Free Guidance Formulation
   - 3.7 Hybrid Noise — Timestep-Dependent FFT Blending
     - 3.7.1 Band-Pass Filtering via 2D FFT
     - 3.7.2 Effective Weight Decay: w_eff(t) = w × (1 − t/T)
     - 3.7.3 Re-normalisation for Stable Training

4. **System Architecture**
   - 4.1 High-Level Architecture Diagram
   - 4.2 UNet Backbone (`diffusion/unet/model.py`)
     - 4.2.1 Encoder Path (Down Blocks)
     - 4.2.2 Bottleneck (Middle Block)
     - 4.2.3 Decoder Path (Up Blocks)
     - 4.2.4 Skip Connections (LIFO Stack)
   - 4.3 Building Blocks (`diffusion/unet/blocks.py`)
     - 4.3.1 Sinusoidal Time Embedding
     - 4.3.2 Residual Block (GroupNorm → SiLU → Conv → Time Injection)
     - 4.3.3 Self-Attention Block
     - 4.3.4 Cross-Attention Block (Text Conditioning)
     - 4.3.5 Downsample & Upsample Layers
   - 4.4 Frozen CLIP Text Encoder (`diffusion/text_encoder.py`)
   - 4.5 Noise Scheduler (`diffusion/noise_scheduler.py`)
     - 4.5.1 Beta Schedule Computation (Linear / Cosine)
     - 4.5.2 Forward Noising — `add_noise(x_start, t, noise)`
     - 4.5.3 Reverse Step — `step(model_output, t, x_t)`
   - 4.6 Hybrid Noise Scheduler (`diffusion/hybrid_noise.py`)
     - 4.6.1 Inheritance from Base NoiseScheduler
     - 4.6.2 FFT Band-Pass Mask Generation
     - 4.6.3 Structured Noise via Frequency Filtering
     - 4.6.4 Timestep-Dependent Blending — `make_hybrid_noise(x, t)`
   - 4.7 DDPM Sampler (`diffusion/sampler.py`)
     - 4.7.1 Unconditional Reverse Process
     - 4.7.2 Classifier-Free Guided Sampling
     - 4.7.3 Image Saving (Grid & Individual)

5. **Configuration System**
   - 5.1 YAML-Driven Configuration (`config/default.yaml`)
   - 5.2 Frozen Dataclasses (`diffusion/config.py`)
     - 5.2.1 `ModelConfig` — UNet Architecture
     - 5.2.2 `DiffusionScheduleConfig` — Noise Schedule
     - 5.2.3 `HybridNoiseConfig` — FFT Noise Parameters
     - 5.2.4 `DataConfig` — Dataset & Loader
     - 5.2.5 `TrainingConfig` — Optimiser & Logging
     - 5.2.6 `SamplingConfig` — Generation Settings
     - 5.2.7 `DiffusionConfig` — Root Config with `resolve_device()`
   - 5.3 Config Loading & Defaults (`load_config()`)

6. **Dataset & Data Pipeline**
   - 6.1 Supported Datasets (CIFAR-10, MNIST)
   - 6.2 Label-to-Caption Mapping (`CaptionedDataset`)
   - 6.3 Data Transformations (Resize → Tensor → Normalise to [-1, 1])
   - 6.4 DataLoader Configuration (Shuffle, Pin Memory, Drop Last)

7. **Training Pipeline**
   - 7.1 Trainer Class (`diffusion/trainer.py`)
     - 7.1.1 Initialisation (Model, Optimiser, Text Encoder)
     - 7.1.2 Training Loop — Epoch → Batch
     - 7.1.3 Single Training Step (`_train_step`)
       - Random Timestep Sampling
       - Noise Generation (Gaussian or Hybrid)
       - Forward Diffusion — q(x_t | x_0)
       - Noise Prediction — ε_θ(x_t, t, context)
       - MSE Loss & Gradient Update
     - 7.1.4 CFG Dropout During Training
     - 7.1.5 Checkpointing & Resume (`load_checkpoint`)
   - 7.2 Hybrid Noise Integration
     - 7.2.1 Automatic Scheduler Selection (config-driven)
     - 7.2.2 Timestep-Aware Noise in Training Loop
   - 7.3 CLI Entry Point (`scripts/train.py`)
     - 7.3.1 `--config` and `--resume` Arguments
     - 7.3.2 Hybrid Noise Detection & Logging

8. **Inference & Sampling Pipeline**
   - 8.1 DDPMSampler Class (`diffusion/sampler.py`)
   - 8.2 Full Reverse Process (T → 0)
   - 8.3 Classifier-Free Guidance at Inference
   - 8.4 Image Post-Processing (Clamp → Rescale → Upscale → Save)
   - 8.5 CLI Entry Point (`scripts/sample.py`)
     - 8.5.1 Arguments: `--checkpoint`, `--prompt`, `--cfg_scale`, `--upscale`, `--single`

9. **Project Structure & Module Layout**
   - 9.1 Directory Tree
     ```
     opus_diff/
     ├── config/
     │   └── default.yaml
     ├── diffusion/
     │   ├── __init__.py
     │   ├── config.py
     │   ├── dataset.py
     │   ├── hybrid_noise.py        ← NEW
     │   ├── noise_scheduler.py
     │   ├── sampler.py
     │   ├── text_encoder.py
     │   ├── trainer.py
     │   └── unet/
     │       ├── __init__.py
     │       ├── blocks.py
     │       └── model.py
     ├── scripts/
     │   ├── train.py
     │   └── sample.py
     ├── tests/
     │   ├── test_smoke.py
     │   └── test_hybrid_noise.py   ← NEW
     ├── colab_train.py
     ├── pyproject.toml
     └── README.md
     ```
   - 9.2 Package Exports (`diffusion/__init__.py`)
   - 9.3 Dependencies (`pyproject.toml`)

10. **Testing & Validation**
    - 10.1 Smoke Tests (`tests/test_smoke.py`) — 6 Tests
      - 10.1.1 Config Loading & Device Resolution
      - 10.1.2 NoiseScheduler Shape Tests (add_noise, step)
      - 10.1.3 UNet Forward Pass Shape
      - 10.1.4 One Training Step — Finite Loss & Gradients
    - 10.2 Hybrid Noise Tests (`tests/test_hybrid_noise.py`) — 22 Tests
      - 10.2.1 Frequency Mask (Shape, Range, Non-Square, Full-Pass)
      - 10.2.2 Structured Noise (Shape, Unit Variance, Zero Mean, FFT Profile)
      - 10.2.3 HybridNoiseScheduler (Inheritance, Shapes, Disabled Mode)
      - 10.2.4 Timestep-Dependent Blending (Early vs Late, Monotonic Decay)
      - 10.2.5 Backward Compatibility (Base Untouched, Default Config)
      - 10.2.6 Training Step Integration (Finite Loss with Hybrid Noise)
    - 10.3 Test Results Summary: **28 passed**

11. **Hybrid Noise Feature — Detailed Design**
    - 11.1 Motivation: Multi-Scale Denoising via Frequency-Aware Corruption
    - 11.2 Algorithm
      - Step 1: Sample Gaussian noise ε ~ N(0, I)
      - Step 2: Generate structured noise via FFT band-pass filtering
      - Step 3: Compute timestep-dependent weight w_eff(t) = w × (1 − t/T)
      - Step 4: Blend — noise = (1 − w_eff) · ε_gauss + w_eff · ε_struct
      - Step 5: Re-normalise to unit variance
    - 11.3 Design Decisions
      - 11.3.1 Inheritance over Modification (base class untouched)
      - 11.3.2 Linear Weight Decay with Timestep
      - 11.3.3 Per-Sample Blending (batched, broadcasting)
      - 11.3.4 Smooth Sigmoid Band-Pass (no hard edges)
    - 11.4 Configuration Reference
      | Parameter | Default | Description |
      |-----------|---------|-------------|
      | `fft_weight` | `0.0` | Blend weight (0 = pure Gaussian) |
      | `fft_low_cut` | `0.1` | Band-pass lower cutoff |
      | `fft_high_cut` | `0.8` | Band-pass upper cutoff |
    - 11.5 Backward Compatibility Guarantees

12. **Experimental Setup**
    - 12.1 Hardware & Software Environment
    - 12.2 Hyperparameter Configuration (Full YAML)
    - 12.3 Training Duration & Epochs
    - 12.4 Dependencies & Versions

13. **Results & Observations**
    - 13.1 Training Loss Curves
    - 13.2 Generated Sample Quality
    - 13.3 Effect of CFG Scale on Outputs
    - 13.4 Unconditional vs Conditioned Outputs
    - 13.5 Impact of Hybrid Noise on Generation Quality

14. **Challenges & Lessons Learned**
    - 14.1 Cross-Attention Integration
    - 14.2 CFG Training Stability
    - 14.3 GPU Memory Constraints
    - 14.4 Debugging Shape Mismatches
    - 14.5 Ensuring Backward Compatibility with Hybrid Noise

15. **Future Work**
    - 15.1 Higher-Resolution Generation (512×512)
    - 15.2 DDIM / Faster Samplers
    - 15.3 LoRA Fine-Tuning
    - 15.4 Web UI Deployment
    - 15.5 Adaptive FFT Band Selection (learnable cutoffs)
    - 15.6 Non-Linear Timestep Decay Schedules

16. **Conclusion**

17. **References**

18. **Appendices**
    - A. Full YAML Configuration (`config/default.yaml`)
    - B. Command-Line Reference
    - C. Full `config.py` Dataclass Hierarchy
    - D. Glossary of Terms

---
