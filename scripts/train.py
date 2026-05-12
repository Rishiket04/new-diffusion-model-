"""
train.py — CLI entry-point for DDPM training.

Usage
-----
    python scripts/train.py                         # uses config/default.yaml
    python scripts/train.py --config path/to.yaml   # custom config
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `diffusion` is importable.
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from diffusion.config import load_config
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.hybrid_noise import HybridNoiseScheduler
from diffusion.unet import UNet
from diffusion.dataset import get_dataloader
from diffusion.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DDPM model.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint (.pt) to resume training from.",
    )
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────
    config = load_config(args.config)
    device = config.resolve_device()
    print(f"Device: {device}")
    print(f"Config loaded from: {args.config}")

    # ── Build components ─────────────────────────────────────────────
    model = UNet(config.model)
    if config.hybrid_noise.fft_weight > 0:
        noise_scheduler = HybridNoiseScheduler(
            config.diffusion, config.hybrid_noise
        )
        print(f"Hybrid noise enabled: fft_weight={config.hybrid_noise.fft_weight}, "
              f"band=[{config.hybrid_noise.fft_low_cut}, {config.hybrid_noise.fft_high_cut}]")
    else:
        noise_scheduler = NoiseScheduler(config.diffusion)
    dataloader = get_dataloader(config.data)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"UNet parameters: {param_count:.2f}M")

    # ── Train ────────────────────────────────────────────────────────
    trainer = Trainer(model, noise_scheduler, dataloader, config)
    
    start_epoch = 1
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume) + 1
        
    trainer.train(start_epoch=start_epoch)
    print("Training complete.")


if __name__ == "__main__":
    main()
