"""
config.py — Typed configuration for the entire diffusion pipeline.

Design:
    A single YAML file is the source of truth.  `load_config()` reads it
    into a hierarchy of frozen dataclasses so every other module gets
    typed, auto-completed access with no magic globals.
"""

from __future__ import annotations

import yaml
import torch
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ── Sub-configs ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyper-parameters for the UNet."""

    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 64
    channel_mults: List[int] = field(default_factory=lambda: [1, 2, 4])
    num_res_blocks: int = 2
    attention_resolutions: List[int] = field(default_factory=lambda: [2])
    time_emb_dim: int = 256
    dropout: float = 0.1
    context_dim: int = 512       # CLIP ViT-B/32 hidden size (0 = unconditional)
    cfg_dropout: float = 0.1     # Probability of dropping text during training (CFG)


@dataclass(frozen=True)
class DiffusionScheduleConfig:
    """Forward-process noise schedule parameters."""

    num_timesteps: int = 1000
    beta_schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 0.02


@dataclass(frozen=True)
class HybridNoiseConfig:
    """FFT-based structured noise blending for the forward process.

    When ``fft_weight == 0.0`` (default), the forward process uses pure
    Gaussian noise — fully backward-compatible with the base model.
    """

    fft_weight: float = 0.0      # Blend weight for structured noise [0, 1]
    fft_low_cut: float = 0.1     # Band-pass lower cutoff (normalised freq)
    fft_high_cut: float = 0.8    # Band-pass upper cutoff (normalised freq)



@dataclass(frozen=True)
class DataConfig:
    """Dataset and data-loading settings."""

    dataset: str = "cifar10"
    image_size: int = 32
    batch_size: int = 64
    num_workers: int = 2


@dataclass(frozen=True)
class TrainingConfig:
    """Optimiser and logging settings."""

    epochs: int = 10
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    log_interval: int = 100
    save_interval: int = 1
    checkpoint_dir: str = "checkpoints"


@dataclass(frozen=True)
class SamplingConfig:
    """Image generation settings."""

    num_samples: int = 16
    output_dir: str = "outputs"
    cfg_scale: float = 7.5       # Classifier-free guidance scale


# ── Root config ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DiffusionConfig:
    """
    Top-level configuration object.

    Every module in the codebase receives *this* object (or one of its
    children) — nothing else is needed.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionScheduleConfig = field(default_factory=DiffusionScheduleConfig)
    hybrid_noise: HybridNoiseConfig = field(default_factory=HybridNoiseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    device: str = "auto"

    def resolve_device(self) -> torch.device:
        """Return a concrete ``torch.device``, resolving ``"auto"``."""
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


# ── Loader ───────────────────────────────────────────────────────────────


def load_config(path: str | Path = "config/default.yaml") -> DiffusionConfig:
    """
    Read a YAML file and return a fully-typed ``DiffusionConfig``.

    Parameters
    ----------
    path : str or Path
        Path to the YAML configuration file.

    Returns
    -------
    DiffusionConfig
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw: dict = yaml.safe_load(f)

    return DiffusionConfig(
        model=ModelConfig(**raw.get("model", {})),
        diffusion=DiffusionScheduleConfig(**raw.get("diffusion", {})),
        hybrid_noise=HybridNoiseConfig(**raw.get("hybrid_noise", {})),
        data=DataConfig(**raw.get("data", {})),
        training=TrainingConfig(**raw.get("training", {})),
        sampling=SamplingConfig(**raw.get("sampling", {})),
        device=raw.get("device", "auto"),
    )
