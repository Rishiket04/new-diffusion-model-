"""
hybrid_noise.py — Hybrid noise mechanism for forward diffusion.

Extends the base NoiseScheduler with an additional structured noise
component generated via frequency-domain (FFT) processing.  The hybrid
noise is a weighted blend of standard Gaussian noise and FFT-shaped
structured noise, giving the model richer noise patterns to learn from.

Design
------
*  ``HybridNoiseScheduler`` **inherits** from ``NoiseScheduler`` so every
   existing call-site that expects a ``NoiseScheduler`` works unchanged.
*  When ``fft_weight == 0`` (the default), the scheduler behaves
   **identically** to the base class — nothing breaks.
*  The structured noise is created by applying a band-pass filter in the
   frequency domain, which encourages the model to learn multi-scale
   denoising rather than treating all frequencies equally.

Usage
-----
>>> from diffusion.config import DiffusionScheduleConfig, HybridNoiseConfig
>>> sched_cfg = DiffusionScheduleConfig()
>>> hybrid_cfg = HybridNoiseConfig(fft_weight=0.3)
>>> scheduler = HybridNoiseScheduler(sched_cfg, hybrid_cfg)
>>> t = torch.randint(0, 1000, (B,))
>>> noise = scheduler.make_hybrid_noise(x_start, t)    # timestep-aware blend
>>> x_t   = scheduler.add_noise(x_start, t, noise)     # works as before
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from diffusion.config import DiffusionScheduleConfig, HybridNoiseConfig
from diffusion.noise_scheduler import NoiseScheduler


# ── FFT Structured-Noise Utilities ──────────────────────────────────────


def _make_frequency_mask(
    h: int,
    w: int,
    low_cut: float,
    high_cut: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Create a 2-D band-pass mask in frequency space.

    Parameters
    ----------
    h, w : int
        Spatial dimensions (height, width).
    low_cut : float  ∈ [0, 1]
        Normalised lower cutoff — frequencies below this are attenuated.
    high_cut : float ∈ [0, 1]
        Normalised upper cutoff — frequencies above this are attenuated.
    device : torch.device

    Returns
    -------
    mask : (H, W) float tensor with values in [0, 1].
    """
    # Frequency coordinates centred at (0, 0) — after fftshift.
    fy = torch.linspace(-1.0, 1.0, h, device=device)
    fx = torch.linspace(-1.0, 1.0, w, device=device)
    grid_y, grid_x = torch.meshgrid(fy, fx, indexing="ij")
    radius = torch.sqrt(grid_x ** 2 + grid_y ** 2)  # normalised radius

    # Smooth band-pass via sigmoid ramps (differentiable, no hard edges).
    sharpness = 10.0
    low_pass = torch.sigmoid(sharpness * (radius - low_cut))
    high_pass = torch.sigmoid(sharpness * (high_cut - radius))
    mask = low_pass * high_pass
    return mask


def generate_structured_noise(
    shape: tuple[int, ...],
    low_cut: float = 0.1,
    high_cut: float = 0.8,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Generate structured noise by filtering Gaussian noise in the
    frequency domain.

    Steps
    -----
    1. Sample standard Gaussian noise.
    2. Apply 2-D FFT → shift zero-frequency to centre.
    3. Multiply by a band-pass mask.
    4. Inverse FFT → take the real part.
    5. Re-normalise to zero mean, unit variance (so it can be blended
       1:1 with Gaussian noise without changing the overall energy).

    Parameters
    ----------
    shape : (B, C, H, W)
    low_cut, high_cut : float
        Band-pass bounds in normalised frequency [0, 1].
    device : torch.device

    Returns
    -------
    structured : (B, C, H, W)  — zero-mean, unit-variance noise with
        suppressed low- and high-frequency content.
    """
    B, C, H, W = shape
    raw_noise = torch.randn(shape, device=device)

    # Build mask once (H, W) and broadcast over B, C.
    mask = _make_frequency_mask(H, W, low_cut, high_cut, device)  # (H, W)

    # FFT per-channel, per-batch element.
    freq = torch.fft.fft2(raw_noise)
    freq_shifted = torch.fft.fftshift(freq, dim=(-2, -1))

    # Apply band-pass.
    freq_filtered = freq_shifted * mask.unsqueeze(0).unsqueeze(0)

    # Back to spatial domain.
    freq_unshifted = torch.fft.ifftshift(freq_filtered, dim=(-2, -1))
    structured = torch.fft.ifft2(freq_unshifted).real

    # Normalise to zero mean, unit variance per-sample.
    structured = structured - structured.mean(dim=(-2, -1), keepdim=True)
    std = structured.std(dim=(-2, -1), keepdim=True)
    structured = structured / (std + 1e-8)

    return structured


# ── Hybrid Noise Scheduler ──────────────────────────────────────────────


class HybridNoiseScheduler(NoiseScheduler):
    """
    Drop-in replacement for ``NoiseScheduler`` that optionally blends
    Gaussian noise with FFT-structured noise during the forward process.

    The blend is **timestep-dependent**: structured noise is strongest at
    early timesteps (low ``t``, where the image still has structure worth
    corrupting with frequency-aware patterns) and linearly decays to pure
    Gaussian at late timesteps (high ``t``, where the signal is nearly
    isotropic noise anyway).

    When ``hybrid_config.fft_weight == 0`` the behaviour is
    **identical** to the base ``NoiseScheduler``.

    Parameters
    ----------
    schedule_config : DiffusionScheduleConfig
        Standard beta-schedule parameters (passed to the base class).
    hybrid_config : HybridNoiseConfig
        Controls the structured noise blend (weight, frequency band).
    """

    def __init__(
        self,
        schedule_config: DiffusionScheduleConfig,
        hybrid_config: HybridNoiseConfig | None = None,
    ) -> None:
        super().__init__(schedule_config)

        if hybrid_config is None:
            hybrid_config = HybridNoiseConfig()  # defaults → pure Gaussian

        self.fft_weight = hybrid_config.fft_weight
        self.fft_low_cut = hybrid_config.fft_low_cut
        self.fft_high_cut = hybrid_config.fft_high_cut

    # ── Public helpers ───────────────────────────────────────────────

    def make_hybrid_noise(
        self, x: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """
        Create a timestep-aware blended noise tensor.

        The effective weight per sample decays linearly with ``t``::

            w_eff(t) = fft_weight × (1 − t / T)

        *  At ``t = 0``  →  ``w_eff = fft_weight``  (maximum structure)
        *  At ``t = T``  →  ``w_eff = 0``            (pure Gaussian)

        This is physically motivated: early diffusion steps corrupt
        structured image content, so frequency-shaped noise is most
        useful there.  Late steps are already near-isotropic, where
        standard Gaussian is sufficient and theoretically correct.

        Parameters
        ----------
        x : (B, C, H, W) — reference tensor (for shape / device).
        t : (B,)          — integer timesteps for each sample.

        Returns
        -------
        noise : (B, C, H, W)  — zero-mean, unit-variance hybrid noise.
        """
        gauss = torch.randn_like(x)

        if self.fft_weight == 0.0:
            return gauss

        structured = generate_structured_noise(
            shape=x.shape,
            low_cut=self.fft_low_cut,
            high_cut=self.fft_high_cut,
            device=x.device,
        )

        # ── Timestep-dependent weight ────────────────────────────────
        # Shape: (B,) → (B, 1, 1, 1) for broadcasting over (B, C, H, W).
        T = self.num_timesteps
        w_eff = self.fft_weight * (1.0 - t.float() / T)
        w_eff = w_eff.view(-1, 1, 1, 1)  # (B, 1, 1, 1)

        # Weighted blend — each sample in the batch gets its own weight.
        blended = (1.0 - w_eff) * gauss + w_eff * structured

        # Re-normalise to unit variance so the noise-prediction target
        # remains well-conditioned.
        blended = blended - blended.mean(dim=(-2, -1), keepdim=True)
        std = blended.std(dim=(-2, -1), keepdim=True)
        blended = blended / (std + 1e-8)

        return blended
