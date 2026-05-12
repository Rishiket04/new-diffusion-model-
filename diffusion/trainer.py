"""
trainer.py — Training loop for the diffusion model.

Encapsulates the epoch → batch loop, loss computation, logging, and
checkpoint saving.  The ``Trainer`` class is the only place where the
training logic lives.

Supports both unconditional and text-conditioned (CFG) training.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion.config import DiffusionConfig
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.hybrid_noise import HybridNoiseScheduler
from diffusion.text_encoder import FrozenCLIPTextEncoder


class Trainer:
    """
    Trains a noise-prediction model using the DDPM objective.

    Usage
    -----
    >>> trainer = Trainer(model, noise_scheduler, dataloader, config)
    >>> trainer.train()

    The training loop:
        1. Sample a batch of clean images ``x_0`` and captions.
        2. Encode captions with the frozen CLIP text encoder.
        3. Randomly drop captions (replace with null embedding) for CFG.
        4. Sample random timesteps ``t ~ Uniform{0, …, T-1}``.
        5. Sample noise ``ε ~ N(0, I)``.
        6. Compute ``x_t = q(x_t | x_0)`` via ``noise_scheduler.add_noise``.
        7. Predict ``ε_θ(x_t, t, context)`` with the model.
        8. Minimise ``MSE(ε, ε_θ)``.
    """

    def __init__(
        self,
        model: nn.Module,
        noise_scheduler: NoiseScheduler,
        dataloader: DataLoader,
        config: DiffusionConfig,
    ) -> None:
        self.device = config.resolve_device()
        self.model = model.to(self.device)
        self.noise_scheduler = noise_scheduler.to(self.device)
        self.dataloader = dataloader
        self.config = config

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
        self.loss_fn = nn.MSELoss()

        # ── Text encoder (frozen) ────────────────────────────────────
        self.use_text = config.model.context_dim > 0
        if self.use_text:
            self.text_encoder = FrozenCLIPTextEncoder().to(self.device)
            self.cfg_dropout = config.model.cfg_dropout
            # Cache the null (unconditional) embedding.
            self._null_emb: torch.Tensor | None = None

    # ── Public API ───────────────────────────────────────────────────

    def train(self, start_epoch: int = 1) -> None:
        """Run the full training loop for ``config.training.epochs``."""
        cfg = self.config.training

        for epoch in range(start_epoch, cfg.epochs + 1):
            self.model.train()
            epoch_loss = 0.0

            progress = tqdm(
                self.dataloader,
                desc=f"Epoch {epoch}/{cfg.epochs}",
                leave=True,
            )

            for step, (images, captions) in enumerate(progress, 1):
                loss = self._train_step(images, captions)
                epoch_loss += loss

                if step % cfg.log_interval == 0 or step == 1:
                    progress.set_postfix(loss=f"{loss:.4f}")

            avg_loss = epoch_loss / len(self.dataloader)
            print(f"  ↳ Epoch {epoch} average loss: {avg_loss:.4f}")

            if epoch % cfg.save_interval == 0:
                self._save_checkpoint(epoch)

    # ── Internals ────────────────────────────────────────────────────

    def _get_null_embedding(self, batch_size: int) -> torch.Tensor:
        """Return cached null embedding, expanded to the given batch size."""
        if self._null_emb is None or self._null_emb.shape[0] != batch_size:
            self._null_emb = self.text_encoder.null_embedding(batch_size).to(
                self.device
            )
        return self._null_emb

    def _train_step(self, images: torch.Tensor, captions) -> float:
        """
        Execute one gradient step and return the scalar loss value.
        """
        images = images.to(self.device)
        batch_size = images.shape[0]

        # ── Text conditioning ────────────────────────────────────────
        context = None
        if self.use_text:
            with torch.no_grad():
                context = self.text_encoder.encode(captions).to(self.device)

            # CFG: randomly drop conditioning for some samples.
            if self.cfg_dropout > 0:
                null_emb = self._get_null_embedding(batch_size)
                drop_mask = (
                    torch.rand(batch_size, device=self.device) < self.cfg_dropout
                )
                # Replace dropped samples with null embedding.
                drop_mask = drop_mask[:, None, None].expand_as(context)
                context = torch.where(drop_mask, null_emb, context)

        # 1. Sample random timesteps.
        t = torch.randint(
            0, self.noise_scheduler.num_timesteps, (batch_size,),
            device=self.device,
        )

        # 2. Sample noise (hybrid or pure Gaussian).
        if isinstance(self.noise_scheduler, HybridNoiseScheduler):
            noise = self.noise_scheduler.make_hybrid_noise(images, t)
        else:
            noise = torch.randn_like(images)

        # 3. Forward diffusion: q(x_t | x_0).
        x_noisy = self.noise_scheduler.add_noise(images, t, noise)

        # 4. Predict noise.
        noise_pred = self.model(x_noisy, t, context)

        # 5. Compute loss & update.
        loss = self.loss_fn(noise_pred, noise)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def _save_checkpoint(self, epoch: int) -> None:
        """Save model + optimiser state to disk."""
        ckpt_dir = Path(self.config.training.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        path = ckpt_dir / f"ddpm_epoch_{epoch:04d}.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )
        print(f"  ✓ Checkpoint saved → {path}")

    def load_checkpoint(self, path: str | Path) -> int:
        """Load model + optimiser state from disk. Returns the epoch it was saved at."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        print(f"  ✓ Resumed from checkpoint → {path} (Epoch {epoch})")
        return epoch
