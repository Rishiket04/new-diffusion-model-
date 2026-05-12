"""
test_smoke.py — Lightweight smoke tests for the diffusion pipeline.

Run:  python -m pytest tests/test_smoke.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import pytest

# Ensure project root is importable.
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from diffusion.config import load_config, DiffusionConfig, ModelConfig, DiffusionScheduleConfig
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.unet import UNet


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def config() -> DiffusionConfig:
    """Return the default config loaded from YAML."""
    return load_config(str(_project_root / "config" / "default.yaml"))


@pytest.fixture
def small_config() -> DiffusionConfig:
    """A tiny config for fast testing."""
    return DiffusionConfig(
        model=ModelConfig(
            in_channels=1,
            out_channels=1,
            base_channels=32,
            channel_mults=[1, 2],
            num_res_blocks=1,
            attention_resolutions=[1],
            time_emb_dim=64,
            dropout=0.0,
        ),
        diffusion=DiffusionScheduleConfig(
            num_timesteps=10,
            beta_schedule="linear",
        ),
    )


# ── Tests ────────────────────────────────────────────────────────────────


class TestConfig:
    """Config loading."""

    def test_load_default(self, config: DiffusionConfig) -> None:
        assert config.diffusion.num_timesteps == 1000
        assert config.model.base_channels == 64

    def test_resolve_device(self, config: DiffusionConfig) -> None:
        device = config.resolve_device()
        assert isinstance(device, torch.device)


class TestNoiseScheduler:
    """Forward noising and reverse step shapes."""

    def test_add_noise_shape(self, small_config: DiffusionConfig) -> None:
        scheduler = NoiseScheduler(small_config.diffusion)
        B, C, H, W = 2, 1, 16, 16
        x = torch.randn(B, C, H, W)
        t = torch.randint(0, small_config.diffusion.num_timesteps, (B,))
        noise = torch.randn_like(x)

        x_noisy = scheduler.add_noise(x, t, noise)
        assert x_noisy.shape == (B, C, H, W)

    def test_step_shape(self, small_config: DiffusionConfig) -> None:
        scheduler = NoiseScheduler(small_config.diffusion)
        B, C, H, W = 2, 1, 16, 16
        x = torch.randn(B, C, H, W)
        model_out = torch.randn_like(x)

        result = scheduler.step(model_out, t=5, x_t=x)
        assert result.shape == (B, C, H, W)


class TestUNet:
    """UNet forward pass."""

    def test_forward_shape(self, small_config: DiffusionConfig) -> None:
        model = UNet(small_config.model)
        B, C, H, W = 2, 1, 16, 16
        x = torch.randn(B, C, H, W)
        t = torch.randint(0, 10, (B,))

        out = model(x, t)
        assert out.shape == (B, small_config.model.out_channels, H, W)


class TestTrainingStep:
    """One training step produces a finite loss."""

    def test_one_step_finite_loss(self, small_config: DiffusionConfig) -> None:
        model = UNet(small_config.model)
        scheduler = NoiseScheduler(small_config.diffusion)

        B, C, H, W = 2, 1, 16, 16
        images = torch.randn(B, C, H, W)
        t = torch.randint(0, small_config.diffusion.num_timesteps, (B,))
        noise = torch.randn_like(images)

        x_noisy = scheduler.add_noise(images, t, noise)
        pred = model(x_noisy, t)
        loss = torch.nn.functional.mse_loss(pred, noise)

        assert torch.isfinite(loss)
        loss.backward()
        # Check gradients exist.
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None
                break
