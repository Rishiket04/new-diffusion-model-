# Text-Conditioned Diffusion Model — Project Report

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

3. **Mathematical Foundation**
   - 3.1 Forward Diffusion Process — q(x_t | x_0)
   - 3.2 Reverse Denoising Process — p(x_{t-1} | x_t)
   - 3.3 Noise Schedules (Linear & Cosine)
   - 3.4 Training Objective (ε-Prediction & MSE Loss)
   - 3.5 Reparameterisation Trick
   - 3.6 Classifier-Free Guidance Formulation

4. **System Architecture**
   - 4.1 High-Level Architecture Diagram
   - 4.2 UNet Backbone
     - 4.2.1 Encoder Path
     - 4.2.2 Bottleneck
     - 4.2.3 Decoder Path
     - 4.2.4 Skip Connections (LIFO Stack)
   - 4.3 Building Blocks
     - 4.3.1 Sinusoidal Time Embedding
     - 4.3.2 Residual Block (GroupNorm, SiLU, Time Injection)
     - 4.3.3 Self-Attention Block
     - 4.3.4 Cross-Attention Block (Text Conditioning)
     - 4.3.5 Downsample & Upsample Layers
   - 4.4 Frozen CLIP Text Encoder
   - 4.5 Noise Scheduler Module
   - 4.6 DDPM Sampler (Reverse Process)

5. **Dataset & Data Pipeline**
   - 5.1 Dataset Selection (CIFAR-10 / MNIST)
   - 5.2 Label-to-Caption Mapping
   - 5.3 Data Loading & Transformations
   - 5.4 Normalisation to [-1, 1]

6. **Implementation Details**
   - 6.1 Project Structure & Module Layout
   - 6.2 Configuration System (YAML + Frozen Dataclasses)
   - 6.3 Training Pipeline (trainer.py)
     - 6.3.1 Training Loop & Loss Computation
     - 6.3.2 CFG Dropout During Training
     - 6.3.3 Checkpointing & Resume
   - 6.4 Inference Pipeline (sampler.py)
     - 6.4.1 Unconditional Sampling
     - 6.4.2 Text-Conditioned Sampling with CFG
     - 6.4.3 Image Upscaling & Saving
   - 6.5 CLI Entry Points (train.py, sample.py)
   - 6.6 Single-File Colab Script (colab_train.py)

7. **Experimental Setup**
   - 7.1 Hardware & Software Environment
   - 7.2 Hyperparameter Configuration
   - 7.3 Training Duration & Epochs
   - 7.4 Dependencies & Versions

8. **Results & Observations**
   - 8.1 Training Loss Curves
   - 8.2 Generated Sample Quality
   - 8.3 Effect of CFG Scale on Outputs
   - 8.4 Unconditional vs Conditioned Outputs

9. **Testing & Validation**
   - 9.1 Smoke Tests (Shape, Gradient, Config)
   - 9.2 Manual Validation

10. **Challenges & Lessons Learned**
    - 10.1 Cross-Attention Integration
    - 10.2 CFG Training Stability
    - 10.3 GPU Memory Constraints
    - 10.4 Debugging Shape Mismatches

11. **Future Work**
    - 11.1 Higher-Resolution Generation
    - 11.2 DDIM / Faster Samplers
    - 11.3 LoRA Fine-Tuning
    - 11.4 Web UI Deployment

12. **Conclusion**

13. **References**

14. **Appendices**
    - A. Full YAML Configuration (default.yaml)
    - B. Command-Line Reference
    - C. Glossary of Terms

---
