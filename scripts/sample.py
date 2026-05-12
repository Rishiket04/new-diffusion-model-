"""
sample.py — CLI entry-point for DDPM image generation.

Usage
-----
    python scripts/sample.py --checkpoint checkpoints/ddpm_epoch_0010.pt
    python scripts/sample.py --checkpoint ckpt.pt --prompt "a photo of a cat"
    python scripts/sample.py --checkpoint ckpt.pt --num_samples 64 --cfg_scale 5.0
    python scripts/sample.py --checkpoint ckpt.pt --prompt "a photo of a cat" --num_samples 1 --upscale 4
    python scripts/sample.py --checkpoint ckpt.pt --prompt "a photo of a cat" --single
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `diffusion` is importable.
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

import torch

from diffusion.config import load_config
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.unet import UNet
from diffusion.sampler import DDPMSampler


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images with DDPM.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a saved model checkpoint.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Text prompt for conditioned generation (e.g. 'a photo of a cat').",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of images to generate (overrides config).",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=None,
        help="Classifier-free guidance scale (overrides config). Higher = more prompt adherence.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output image path (overrides config).",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="Save each sample as a separate image file instead of a grid.",
    )
    parser.add_argument(
        "--upscale",
        type=int,
        default=1,
        help="Factor to enlarge images (e.g. 4 turns 32x32 into 128x128).",
    )
    args = parser.parse_args()

    # ── Load config ──────────────────────────────────────────────────
    config = load_config(args.config)
    device = config.resolve_device()
    print(f"Device: {device}")

    # ── Build model & load weights ───────────────────────────────────
    model = UNet(config.model)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint: {args.checkpoint}")

    # ── Override CFG scale if provided ───────────────────────────────
    if args.cfg_scale is not None:
        # Create a new SamplingConfig with the overridden cfg_scale.
        from dataclasses import replace
        sampling_cfg = replace(config.sampling, cfg_scale=args.cfg_scale)
        config = replace(config, sampling=sampling_cfg)

    # ── Sample ───────────────────────────────────────────────────────
    noise_scheduler = NoiseScheduler(config.diffusion)
    sampler = DDPMSampler(model, noise_scheduler, config)

    if args.prompt:
        print(f'Prompt: "{args.prompt}"')
        print(f"CFG scale: {config.sampling.cfg_scale}")

    path = sampler.sample_and_save(
        prompt=args.prompt,
        path=args.output,
        num_samples=args.num_samples,
        save_individual=args.single,
        upscale=args.upscale,
    )
    print(f"Done! Samples at: {path}")


if __name__ == "__main__":
    main()
