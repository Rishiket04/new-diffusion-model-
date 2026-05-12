"""
sampler.py — Reverse-process image generation (DDPM sampling).

Starting from pure Gaussian noise, iterates backward through all
``T`` timesteps using ``NoiseScheduler.step()`` to produce clean images.

Supports text-conditioned generation with classifier-free guidance (CFG).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from diffusion.config import DiffusionConfig
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.text_encoder import FrozenCLIPTextEncoder


class DDPMSampler:
    """
    Generate images by reversing the diffusion process.

    Usage
    -----
    >>> sampler = DDPMSampler(model, noise_scheduler, config)
    >>> images = sampler.sample(prompt="a photo of a cat")
    """

    def __init__(
        self,
        model: nn.Module,
        noise_scheduler: NoiseScheduler,
        config: DiffusionConfig,
    ) -> None:
        self.device = config.resolve_device()
        self.model = model.to(self.device).eval()
        self.noise_scheduler = noise_scheduler.to(self.device)
        self.config = config

        # ── Text encoder (frozen) ────────────────────────────────────
        self.use_text = config.model.context_dim > 0
        if self.use_text:
            self.text_encoder = FrozenCLIPTextEncoder().to(self.device)
            self.cfg_scale = config.sampling.cfg_scale

    # ── Public API ───────────────────────────────────────────────────

    @torch.no_grad()
    def sample(
        self,
        prompt: str | None = None,
        num_samples: int | None = None,
    ) -> torch.Tensor:
        """
        Run the full reverse process T → 0.

        Parameters
        ----------
        prompt : str, optional
            Text prompt for conditioned generation.
            Ignored if the model is unconditional.
        num_samples : int, optional
            Number of images to generate.  Defaults to
            ``config.sampling.num_samples``.

        Returns
        -------
        images : (N, C, H, W) tensor in [-1, 1].
        """
        n = num_samples or self.config.sampling.num_samples
        shape = (
            n,
            self.config.model.in_channels,
            self.config.data.image_size,
            self.config.data.image_size,
        )

        # ── Prepare text embeddings ──────────────────────────────────
        context = None
        null_context = None
        if self.use_text and prompt is not None:
            # Encode prompt — repeat for the whole batch.
            context = self.text_encoder.encode([prompt]).to(self.device)
            context = context.expand(n, -1, -1)  # (N, seq_len, dim)

            # Null embedding for CFG.
            null_context = self.text_encoder.null_embedding(n).to(self.device)

        # Start from pure noise.
        x = torch.randn(shape, device=self.device)

        for t in tqdm(
            reversed(range(self.noise_scheduler.num_timesteps)),
            total=self.noise_scheduler.num_timesteps,
            desc="Sampling",
        ):
            t_batch = torch.full(
                (n,), t, device=self.device, dtype=torch.long
            )

            if context is not None and self.cfg_scale > 1.0:
                # ── Classifier-free guidance ─────────────────────────
                # Predict conditioned noise.
                noise_cond = self.model(x, t_batch, context)
                # Predict unconditioned noise.
                noise_uncond = self.model(x, t_batch, null_context)
                # Guided noise: blend unconditioned + conditioned.
                noise_pred = noise_uncond + self.cfg_scale * (
                    noise_cond - noise_uncond
                )
            else:
                noise_pred = self.model(x, t_batch, context)

            x = self.noise_scheduler.step(noise_pred, t, x)

        return x.clamp(-1, 1)

    def sample_and_save(
        self,
        prompt: str | None = None,
        path: str | Path | None = None,
        num_samples: int | None = None,
        save_individual: bool = False,
        upscale: int = 1,
    ) -> Path:
        """
        Generate images and save them.

        Parameters
        ----------
        prompt : str, optional
            Text prompt for conditioned generation.
        path : str or Path, optional
            Output file path (grid mode) or output directory
            (individual mode).  Defaults to
            ``<config.sampling.output_dir>/samples.png`` for grid mode
            or ``<config.sampling.output_dir>/`` for individual mode.
        num_samples : int, optional
        save_individual : bool
            If True, save each sample as a separate image file instead
            of combining them into a single grid.
        upscale : int
            Factor to enlarge images before saving (e.g. 4 turns
            32×32 → 128×128).  Uses bicubic interpolation.

        Returns
        -------
        Path to the saved image (grid) or output directory (individual).
        """
        images = self.sample(prompt=prompt, num_samples=num_samples)

        # Rescale from [-1, 1] → [0, 1] for saving.
        images_01 = images * 0.5 + 0.5

        # ── Upscale if requested ─────────────────────────────────────
        if upscale > 1:
            h, w = images_01.shape[2], images_01.shape[3]
            images_01 = F.interpolate(
                images_01,
                size=(h * upscale, w * upscale),
                mode="bicubic",
                align_corners=False,
            ).clamp(0, 1)

        if save_individual:
            # ── Save each image as a separate file ───────────────────
            out_dir = Path(path) if path else Path(self.config.sampling.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

            for i, img in enumerate(images_01):
                img_path = out_dir / f"sample_{i:04d}.png"
                save_image(img, img_path)

            label = f'for "{prompt}" ' if prompt else ""
            print(f"  ✓ {len(images)} samples {label}saved → {out_dir}/")
            return out_dir
        else:
            # ── Save as a single grid ────────────────────────────────
            if path is None:
                out_dir = Path(self.config.sampling.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / "samples.png"
            else:
                path = Path(path)
                path.parent.mkdir(parents=True, exist_ok=True)

            save_image(images_01, path, nrow=int(len(images) ** 0.5))
            if prompt:
                print(f'  ✓ Samples for "{prompt}" saved → {path}')
            else:
                print(f"  ✓ Samples saved → {path}")
            return path
