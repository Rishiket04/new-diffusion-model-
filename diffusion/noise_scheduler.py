"""
noise_scheduler.py — Forward diffusion process and reverse-step math.

Implements the noise schedule (linear / cosine), the forward noising
operation q(x_t | x_0), and the single reverse step p(x_{t-1} | x_t)
used during sampling.

All schedule tensors are stored as registered buffers so they
automatically move to the correct device with the model.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from diffusion.config import DiffusionScheduleConfig


class NoiseScheduler(nn.Module):
    """
    Pre-computes and stores the full β / α schedule and exposes two
    core operations:

    1. ``add_noise``  — q(x_t | x_0)  (training)
    2. ``step``       — p(x_{t-1} | x_t)  (sampling)
    """

    def __init__(self, config: DiffusionScheduleConfig) -> None:
        super().__init__()
        self.num_timesteps = config.num_timesteps

        # ── Compute betas ────────────────────────────────────────────
        betas = self._make_beta_schedule(
            schedule=config.beta_schedule,
            num_timesteps=config.num_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
        )

        # ── Derived quantities ───────────────────────────────────────
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat(
            [torch.tensor([1.0]), alpha_cumprod[:-1]]
        )

        # Register everything as buffers (not parameters).
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("alpha_cumprod_prev", alpha_cumprod_prev)

        # Useful pre-computed values for q(x_t | x_0).
        self.register_buffer(
            "sqrt_alpha_cumprod", torch.sqrt(alpha_cumprod)
        )
        self.register_buffer(
            "sqrt_one_minus_alpha_cumprod",
            torch.sqrt(1.0 - alpha_cumprod),
        )

        # Useful pre-computed values for p(x_{t-1} | x_t).
        self.register_buffer(
            "sqrt_recip_alphas", torch.sqrt(1.0 / alphas)
        )
        # Posterior variance: β̃_t = β_t · (1 − ᾱ_{t-1}) / (1 − ᾱ_t)
        posterior_variance = (
            betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)

    # ── Public API ───────────────────────────────────────────────────

    def add_noise(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward process: q(x_t | x_0) via the reparameterisation trick.

        Parameters
        ----------
        x_start : (B, C, H, W)  — clean images in [-1, 1].
        t       : (B,)          — integer timesteps.
        noise   : (B, C, H, W)  — ε ~ N(0, I), same shape as x_start.

        Returns
        -------
        x_t : (B, C, H, W) — noised images at timestep t.
        """
        sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, t, x_start.shape)
        sqrt_one_minus = self._extract(
            self.sqrt_one_minus_alpha_cumprod, t, x_start.shape
        )
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    @torch.no_grad()
    def step(
        self,
        model_output: torch.Tensor,
        t: int,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reverse step: p(x_{t-1} | x_t).

        Computes the mean of the posterior and optionally adds noise
        (skipped at t = 0).

        Parameters
        ----------
        model_output : (B, C, H, W) — predicted noise ε_θ(x_t, t).
        t            : int          — current (scalar) timestep.
        x_t          : (B, C, H, W) — current noisy sample.

        Returns
        -------
        x_{t-1} : (B, C, H, W)
        """
        beta_t = self.betas[t]
        sqrt_one_minus = self.sqrt_one_minus_alpha_cumprod[t]
        sqrt_recip = self.sqrt_recip_alphas[t]

        # Predicted mean μ_θ
        mean = sqrt_recip * (x_t - beta_t / sqrt_one_minus * model_output)

        if t == 0:
            return mean

        # Add noise for t > 0
        variance = self.posterior_variance[t]
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(variance) * noise

    # ── Internals ────────────────────────────────────────────────────

    @staticmethod
    def _extract(
        schedule: torch.Tensor, t: torch.Tensor, shape: torch.Size
    ) -> torch.Tensor:
        """
        Gather values from ``schedule`` at indices ``t`` and reshape
        for broadcasting against a (B, C, H, W) tensor.
        """
        batch_size = t.shape[0]
        out = schedule.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(shape) - 1)))

    @staticmethod
    def _make_beta_schedule(
        schedule: str,
        num_timesteps: int,
        beta_start: float,
        beta_end: float,
    ) -> torch.Tensor:
        """Return a 1-D tensor of betas for the chosen schedule type."""
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, num_timesteps)

        if schedule == "cosine":
            # Nichol & Dhariwal (2021) cosine schedule.
            steps = torch.arange(num_timesteps + 1, dtype=torch.float64)
            alpha_bar = torch.cos(
                ((steps / num_timesteps) + 0.008) / 1.008 * math.pi / 2
            ) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
            return torch.clip(betas, 0.0001, 0.9999).float()

        raise ValueError(f"Unknown beta schedule: {schedule!r}")
