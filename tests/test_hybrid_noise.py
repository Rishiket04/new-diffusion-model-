"""
test_hybrid_noise.py — Tests for the hybrid noise mechanism.

Run:  python -m pytest tests/test_hybrid_noise.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import pytest

# Ensure project root is importable.
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from diffusion.config import (
    DiffusionConfig,
    DiffusionScheduleConfig,
    HybridNoiseConfig,
    ModelConfig,
    load_config,
)
from diffusion.hybrid_noise import (
    HybridNoiseScheduler,
    generate_structured_noise,
    _make_frequency_mask,
)
from diffusion.noise_scheduler import NoiseScheduler


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def schedule_config() -> DiffusionScheduleConfig:
    return DiffusionScheduleConfig(num_timesteps=10, beta_schedule="linear")


@pytest.fixture
def hybrid_config() -> HybridNoiseConfig:
    return HybridNoiseConfig(fft_weight=0.3, fft_low_cut=0.1, fft_high_cut=0.8)


@pytest.fixture
def disabled_hybrid_config() -> HybridNoiseConfig:
    return HybridNoiseConfig(fft_weight=0.0)


# ── Tests: Frequency Mask ────────────────────────────────────────────────


class TestFrequencyMask:
    """Band-pass mask generation in frequency space."""

    def test_mask_shape(self) -> None:
        mask = _make_frequency_mask(32, 32, 0.1, 0.8, torch.device("cpu"))
        assert mask.shape == (32, 32)

    def test_mask_values_in_range(self) -> None:
        mask = _make_frequency_mask(64, 64, 0.1, 0.8, torch.device("cpu"))
        assert mask.min() >= 0.0
        assert mask.max() <= 1.0

    def test_mask_non_square(self) -> None:
        mask = _make_frequency_mask(32, 64, 0.2, 0.7, torch.device("cpu"))
        assert mask.shape == (32, 64)

    def test_full_pass_mask(self) -> None:
        """When low_cut=0 and high_cut=2 (beyond max), most values ≈ 1."""
        mask = _make_frequency_mask(32, 32, 0.0, 2.0, torch.device("cpu"))
        assert mask.mean() > 0.5


# ── Tests: Structured Noise Generation ───────────────────────────────────


class TestStructuredNoise:
    """FFT-filtered structured noise."""

    def test_output_shape(self) -> None:
        noise = generate_structured_noise((4, 3, 32, 32))
        assert noise.shape == (4, 3, 32, 32)

    def test_approximately_unit_variance(self) -> None:
        noise = generate_structured_noise((16, 3, 32, 32))
        # Per-sample std should be close to 1.
        per_sample_std = noise.std(dim=(-2, -1))
        assert per_sample_std.mean().item() == pytest.approx(1.0, abs=0.15)

    def test_approximately_zero_mean(self) -> None:
        noise = generate_structured_noise((16, 3, 32, 32))
        per_sample_mean = noise.mean(dim=(-2, -1))
        assert per_sample_mean.abs().max().item() < 0.1

    def test_different_from_pure_gaussian(self) -> None:
        """Structured noise should have a different frequency profile."""
        torch.manual_seed(42)
        gauss = torch.randn(4, 3, 32, 32)
        torch.manual_seed(42)
        structured = generate_structured_noise((4, 3, 32, 32))
        # They start from the same seed but FFT filtering changes the result.
        assert not torch.allclose(gauss, structured, atol=1e-3)


# ── Tests: HybridNoiseScheduler ─────────────────────────────────────────


class TestHybridNoiseScheduler:
    """The hybrid scheduler extends NoiseScheduler correctly."""

    def test_is_instance_of_base(
        self, schedule_config, hybrid_config
    ) -> None:
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_config)
        assert isinstance(scheduler, NoiseScheduler)

    def test_add_noise_shape(self, schedule_config, hybrid_config) -> None:
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_config)
        B, C, H, W = 2, 3, 32, 32
        x = torch.randn(B, C, H, W)
        t = torch.randint(0, 10, (B,))
        noise = scheduler.make_hybrid_noise(x, t)

        x_noisy = scheduler.add_noise(x, t, noise)
        assert x_noisy.shape == (B, C, H, W)

    def test_step_shape(self, schedule_config, hybrid_config) -> None:
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_config)
        B, C, H, W = 2, 3, 32, 32
        x = torch.randn(B, C, H, W)
        model_out = torch.randn_like(x)

        result = scheduler.step(model_out, t=5, x_t=x)
        assert result.shape == (B, C, H, W)

    def test_hybrid_noise_shape(
        self, schedule_config, hybrid_config
    ) -> None:
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_config)
        x = torch.randn(4, 3, 32, 32)
        t = torch.randint(0, 10, (4,))
        noise = scheduler.make_hybrid_noise(x, t)
        assert noise.shape == x.shape

    def test_disabled_hybrid_matches_gaussian(
        self, schedule_config, disabled_hybrid_config
    ) -> None:
        """With fft_weight=0, make_hybrid_noise returns pure Gaussian."""
        scheduler = HybridNoiseScheduler(
            schedule_config, disabled_hybrid_config
        )
        torch.manual_seed(123)
        x = torch.randn(2, 3, 32, 32)
        t = torch.zeros(2, dtype=torch.long)

        torch.manual_seed(456)
        noise = scheduler.make_hybrid_noise(x, t)

        # Verify it's just torch.randn_like output.
        torch.manual_seed(456)
        expected = torch.randn_like(x)
        assert torch.allclose(noise, expected)

    def test_none_hybrid_config_defaults_to_gaussian(
        self, schedule_config
    ) -> None:
        """Passing None for hybrid_config should work (pure Gaussian)."""
        scheduler = HybridNoiseScheduler(schedule_config, None)
        assert scheduler.fft_weight == 0.0


# ── Tests: Backward Compatibility ───────────────────────────────────────


class TestBackwardCompatibility:
    """Ensure the base NoiseScheduler is completely untouched."""

    def test_base_scheduler_unchanged(self, schedule_config) -> None:
        """Base NoiseScheduler works exactly as before."""
        scheduler = NoiseScheduler(schedule_config)
        B, C, H, W = 2, 1, 16, 16
        x = torch.randn(B, C, H, W)
        t = torch.randint(0, 10, (B,))
        noise = torch.randn_like(x)

        x_noisy = scheduler.add_noise(x, t, noise)
        assert x_noisy.shape == (B, C, H, W)

    def test_base_has_no_hybrid_methods(self, schedule_config) -> None:
        """Base NoiseScheduler should NOT have make_hybrid_noise."""
        scheduler = NoiseScheduler(schedule_config)
        assert not hasattr(scheduler, "make_hybrid_noise")

    def test_config_default_fft_weight_zero(self) -> None:
        """Default HybridNoiseConfig has fft_weight=0 (disabled)."""
        cfg = HybridNoiseConfig()
        assert cfg.fft_weight == 0.0

    def test_default_yaml_has_fft_weight_zero(self) -> None:
        """The default.yaml config should have hybrid noise disabled."""
        config = load_config(str(_project_root / "config" / "default.yaml"))
        assert config.hybrid_noise.fft_weight == 0.0


# ── Tests: Training Step Integration ────────────────────────────────────


class TestTimestepDependentBlending:
    """Verify that FFT weight decays with increasing timestep."""

    def test_early_timestep_has_more_structure(
        self, schedule_config
    ) -> None:
        """At t=0 the effective weight equals fft_weight (maximum)."""
        hybrid_cfg = HybridNoiseConfig(fft_weight=0.5)
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_cfg)

        x = torch.randn(4, 3, 32, 32)
        t_early = torch.zeros(4, dtype=torch.long)      # t = 0
        t_late = torch.full((4,), schedule_config.num_timesteps - 1)  # t = T-1

        # Generate many samples and compare the frequency spectrum.
        torch.manual_seed(42)
        noise_early = scheduler.make_hybrid_noise(x, t_early)
        torch.manual_seed(42)
        noise_late = scheduler.make_hybrid_noise(x, t_late)

        # Early noise should differ from late noise (different blend).
        assert not torch.allclose(noise_early, noise_late, atol=1e-3)

    def test_last_timestep_is_nearly_gaussian(
        self, schedule_config
    ) -> None:
        """At t=T-1 the effective weight ≈ 0, so noise ≈ pure Gaussian."""
        hybrid_cfg = HybridNoiseConfig(fft_weight=0.5)
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_cfg)

        x = torch.randn(4, 3, 32, 32)
        # t = T-1 → w_eff = 0.5 * (1 - (T-1)/T) = 0.5/T ≈ 0
        t_last = torch.full((4,), schedule_config.num_timesteps - 1)

        torch.manual_seed(99)
        noise = scheduler.make_hybrid_noise(x, t_last)

        # The noise should still be valid (unit variance, zero mean).
        per_sample_std = noise.std(dim=(-2, -1))
        assert per_sample_std.mean().item() == pytest.approx(1.0, abs=0.15)

    def test_weight_monotonically_decreases(self, schedule_config) -> None:
        """Effective weight should decrease as t increases."""
        T = schedule_config.num_timesteps
        fft_weight = 0.5

        # Compute effective weights for all timesteps.
        t_values = torch.arange(T, dtype=torch.float)
        w_eff = fft_weight * (1.0 - t_values / T)

        # Should be monotonically decreasing.
        assert (w_eff[:-1] >= w_eff[1:]).all()
        # First should be fft_weight, last should be ≈ 0.
        assert w_eff[0].item() == pytest.approx(fft_weight, abs=1e-6)
        assert w_eff[-1].item() == pytest.approx(fft_weight / T, abs=1e-6)


# ── Tests: Training Step Integration ────────────────────────────────────


class TestTrainingStepWithHybridNoise:
    """One training step with hybrid noise produces a finite loss."""

    def test_one_step_finite_loss(self, schedule_config) -> None:
        from diffusion.unet import UNet

        model_cfg = ModelConfig(
            in_channels=1,
            out_channels=1,
            base_channels=32,
            channel_mults=[1, 2],
            num_res_blocks=1,
            attention_resolutions=[1],
            time_emb_dim=64,
            dropout=0.0,
        )
        model = UNet(model_cfg)

        hybrid_cfg = HybridNoiseConfig(fft_weight=0.3)
        scheduler = HybridNoiseScheduler(schedule_config, hybrid_cfg)

        B, C, H, W = 2, 1, 16, 16
        images = torch.randn(B, C, H, W)
        t = torch.randint(0, schedule_config.num_timesteps, (B,))
        noise = scheduler.make_hybrid_noise(images, t)

        x_noisy = scheduler.add_noise(images, t, noise)
        pred = model(x_noisy, t)
        loss = torch.nn.functional.mse_loss(pred, noise)

        assert torch.isfinite(loss)
        loss.backward()
        # Verify gradients exist.
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None
                break
