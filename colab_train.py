"""
colab_train.py — Complete Text-to-Image DDPM Training code in a single file.
Suitable for running in a Jupyter Notebook / Colab environment smoothly.

Features:
    - Frozen CLIP text encoder for conditioning
    - Cross-attention in UNet for text injection
    - Classifier-free guidance (CFG) during training and sampling
    - CIFAR-10 class labels mapped to natural language captions
"""

from __future__ import annotations

import os
import math
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm.auto import tqdm
from dataclasses import dataclass, field, replace
from transformers import CLIPTextModel, CLIPTokenizer

# ==============================================================================
# Configuration
# ==============================================================================

@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 3
    out_channels: int = 3
    base_channels: int = 64
    channel_mults: List[int] = field(default_factory=lambda: [1, 2, 4])
    num_res_blocks: int = 2
    attention_resolutions: List[int] = field(default_factory=lambda: [2])
    time_emb_dim: int = 256
    dropout: float = 0.1
    context_dim: int = 512       # CLIP ViT-B/32 hidden size (0 = unconditional)
    cfg_dropout: float = 0.1     # Probability of dropping text for CFG training

@dataclass(frozen=True)
class DiffusionScheduleConfig:
    num_timesteps: int = 1000
    beta_schedule: str = "linear"
    beta_start: float = 1e-4
    beta_end: float = 0.02

@dataclass(frozen=True)
class DataConfig:
    dataset: str = "cifar10"
    image_size: int = 32
    batch_size: int = 64
    num_workers: int = 2

@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 10
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    log_interval: int = 100
    save_interval: int = 1
    checkpoint_dir: str = "checkpoints"

@dataclass(frozen=True)
class SamplingConfig:
    num_samples: int = 16
    output_dir: str = "outputs"
    cfg_scale: float = 7.5

@dataclass(frozen=True)
class DiffusionConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionScheduleConfig = field(default_factory=DiffusionScheduleConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    device: str = "auto"

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

# ==============================================================================
# CLIP Text Encoder (Frozen)
# ==============================================================================

class FrozenCLIPTextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        max_length: int = 77,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPTextModel.from_pretrained(model_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.context_dim = self.model.config.hidden_size

    @torch.no_grad()
    def forward(self, prompts: str | List[str]) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.model.device)
        attention_mask = tokens.attention_mask.to(self.model.device)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state

    def encode(self, prompts):
        return self.forward(prompts)

    def null_embedding(self, batch_size: int = 1) -> torch.Tensor:
        return self.forward([""] * batch_size)


# ==============================================================================
# Dataset Helpers
# ==============================================================================

CIFAR10_CAPTIONS = {
    0: "a photo of an airplane",
    1: "a photo of an automobile",
    2: "a photo of a bird",
    3: "a photo of a cat",
    4: "a photo of a deer",
    5: "a photo of a dog",
    6: "a photo of a frog",
    7: "a photo of a horse",
    8: "a photo of a ship",
    9: "a photo of a truck",
}

MNIST_CAPTIONS = {
    i: f"a handwritten digit {i}" for i in range(10)
}

class CaptionedDataset(Dataset):
    def __init__(self, base_dataset, captions):
        self.base_dataset = base_dataset
        self.captions = captions

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        caption = self.captions.get(label, "")
        return image, caption


def _get_dataset_class(name: str):
    registry = {
        "mnist": datasets.MNIST,
        "cifar10": datasets.CIFAR10,
    }
    name_lower = name.lower()
    if name_lower not in registry:
        raise ValueError(f"Unknown dataset {name!r}. Choose from: {list(registry.keys())}")
    return registry[name_lower]

def _get_caption_map(name: str):
    maps = {"mnist": MNIST_CAPTIONS, "cifar10": CIFAR10_CAPTIONS}
    return maps.get(name.lower(), {})

def get_dataloader(config: DataConfig) -> DataLoader:
    n_channels = 3 if config.dataset.lower() in ("cifar10",) else 1
    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * n_channels, [0.5] * n_channels),
    ])
    dataset_cls = _get_dataset_class(config.dataset)
    base_dataset = dataset_cls(
        root="./data", train=True, download=True, transform=transform,
    )
    dataset = CaptionedDataset(base_dataset, _get_caption_map(config.dataset))
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

# ==============================================================================
# UNet Blocks
# ==============================================================================

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10_000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return self.mlp(emb)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        if in_channels == out_channels:
            self.skip_conv = nn.Identity()
        else:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip_conv(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, C, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        scale = C ** -0.5
        attn = torch.bmm(q.permute(0, 2, 1), k) * scale
        attn = F.softmax(attn, dim=-1)
        h = torch.bmm(v, attn.permute(0, 2, 1))
        h = h.reshape(B, C, H, W)
        return x + self.proj_out(h)


class CrossAttentionBlock(nn.Module):
    def __init__(self, channels, context_dim):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Linear(context_dim, channels)
        self.v_proj = nn.Linear(context_dim, channels)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x, context):
        B, C, H, W = x.shape
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, C, H * W)
        k = self.k_proj(context).permute(0, 2, 1)
        v = self.v_proj(context).permute(0, 2, 1)
        scale = C ** -0.5
        attn = torch.bmm(q.permute(0, 2, 1), k) * scale
        attn = F.softmax(attn, dim=-1)
        h = torch.bmm(v, attn.permute(0, 2, 1))
        h = h.reshape(B, C, H, W)
        return x + self.proj_out(h)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# ==============================================================================
# UNet Model (Text-Conditioned)
# ==============================================================================

class UNet(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        time_dim = config.time_emb_dim
        base_ch = config.base_channels
        ch_mults = config.channel_mults
        n_res = config.num_res_blocks
        attn_res = set(config.attention_resolutions)
        dropout = config.dropout
        n_levels = len(ch_mults)
        context_dim = config.context_dim

        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.init_conv = nn.Conv2d(config.in_channels, base_ch, 3, padding=1)

        self.input_blocks = nn.ModuleList()
        skip_channels: list[int] = []
        ch = base_ch
        skip_channels.append(ch)

        for level in range(n_levels):
            out_ch = base_ch * ch_mults[level]
            for _ in range(n_res):
                layers = nn.ModuleList([ResidualBlock(ch, out_ch, time_dim, dropout)])
                if level in attn_res:
                    layers.append(AttentionBlock(out_ch))
                    if context_dim > 0:
                        layers.append(CrossAttentionBlock(out_ch, context_dim))
                self.input_blocks.append(layers)
                ch = out_ch
                skip_channels.append(ch)
            if level < n_levels - 1:
                self.input_blocks.append(nn.ModuleList([Downsample(ch)]))
                skip_channels.append(ch)

        self.mid_res1 = ResidualBlock(ch, ch, time_dim, dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_cross_attn = (
            CrossAttentionBlock(ch, context_dim) if context_dim > 0 else None
        )
        self.mid_res2 = ResidualBlock(ch, ch, time_dim, dropout)

        self.output_blocks = nn.ModuleList()
        for level in reversed(range(n_levels)):
            out_ch = base_ch * ch_mults[level]
            for i in range(n_res + 1):
                skip_ch = skip_channels.pop()
                layers = nn.ModuleList([
                    ResidualBlock(ch + skip_ch, out_ch, time_dim, dropout),
                ])
                if level in attn_res:
                    layers.append(AttentionBlock(out_ch))
                    if context_dim > 0:
                        layers.append(CrossAttentionBlock(out_ch, context_dim))
                if i == n_res and level > 0:
                    layers.append(Upsample(out_ch))
                self.output_blocks.append(layers)
                ch = out_ch

        assert len(skip_channels) == 0

        self.final_norm = nn.GroupNorm(min(32, ch), ch)
        self.final_conv = nn.Conv2d(ch, config.out_channels, 3, padding=1)

    def forward(self, x, t, context=None):
        t_emb = self.time_embedding(t)
        h = self.init_conv(x)

        skips = [h]
        for layers in self.input_blocks:
            if isinstance(layers[0], Downsample):
                h = layers[0](h)
            else:
                h = layers[0](h, t_emb)
                for extra in layers[1:]:
                    if isinstance(extra, CrossAttentionBlock):
                        if context is not None:
                            h = extra(h, context)
                    else:
                        h = extra(h)
            skips.append(h)

        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        if self.mid_cross_attn is not None and context is not None:
            h = self.mid_cross_attn(h, context)
        h = self.mid_res2(h, t_emb)

        for layers in self.output_blocks:
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = layers[0](h, t_emb)
            for extra in layers[1:]:
                if isinstance(extra, CrossAttentionBlock):
                    if context is not None:
                        h = extra(h, context)
                elif isinstance(extra, AttentionBlock):
                    h = extra(h)
                elif isinstance(extra, Upsample):
                    h = extra(h)

        h = F.silu(self.final_norm(h))
        return self.final_conv(h)


# ==============================================================================
# Noise Scheduler
# ==============================================================================

class NoiseScheduler(nn.Module):
    def __init__(self, config: DiffusionScheduleConfig) -> None:
        super().__init__()
        self.num_timesteps = config.num_timesteps
        betas = self._make_beta_schedule(
            config.beta_schedule, config.num_timesteps,
            config.beta_start, config.beta_end,
        )
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat([torch.tensor([1.0]), alpha_cumprod[:-1]])

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("alpha_cumprod_prev", alpha_cumprod_prev)
        self.register_buffer("sqrt_alpha_cumprod", torch.sqrt(alpha_cumprod))
        self.register_buffer("sqrt_one_minus_alpha_cumprod", torch.sqrt(1.0 - alpha_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        posterior_variance = betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

    def add_noise(self, x_start, t, noise):
        sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, t, x_start.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x_start.shape)
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    @torch.no_grad()
    def step(self, model_output, t, x_t):
        beta_t = self.betas[t]
        sqrt_one_minus = self.sqrt_one_minus_alpha_cumprod[t]
        sqrt_recip = self.sqrt_recip_alphas[t]
        mean = sqrt_recip * (x_t - beta_t / sqrt_one_minus * model_output)
        if t == 0:
            return mean
        variance = self.posterior_variance[t]
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(variance) * noise

    @staticmethod
    def _extract(schedule, t, shape):
        batch_size = t.shape[0]
        out = schedule.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(shape) - 1)))

    @staticmethod
    def _make_beta_schedule(schedule, num_timesteps, beta_start, beta_end):
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, num_timesteps)
        if schedule == "cosine":
            steps = torch.arange(num_timesteps + 1, dtype=torch.float64)
            alpha_bar = torch.cos(((steps / num_timesteps) + 0.008) / 1.008 * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
            return torch.clip(betas, 0.0001, 0.9999).float()
        raise ValueError(f"Unknown beta schedule: {schedule!r}")


# ==============================================================================
# Sampler (with CFG)
# ==============================================================================

class DDPMSampler:
    def __init__(self, model, noise_scheduler, config, text_encoder=None):
        self.device = config.resolve_device()
        self.model = model.to(self.device).eval()
        self.noise_scheduler = noise_scheduler.to(self.device)
        self.config = config
        self.use_text = config.model.context_dim > 0
        if self.use_text:
            self.text_encoder = (
                text_encoder if text_encoder is not None
                else FrozenCLIPTextEncoder()
            ).to(self.device)
            self.cfg_scale = config.sampling.cfg_scale

    @torch.no_grad()
    def sample(self, prompt=None, num_samples=None):
        n = num_samples or self.config.sampling.num_samples
        shape = (
            n, self.config.model.in_channels,
            self.config.data.image_size, self.config.data.image_size,
        )
        context = None
        null_context = None
        if self.use_text and prompt is not None:
            context = self.text_encoder.encode([prompt]).to(self.device)
            context = context.expand(n, -1, -1)
            null_context = self.text_encoder.null_embedding(n).to(self.device)

        x = torch.randn(shape, device=self.device)
        for t in tqdm(
            reversed(range(self.noise_scheduler.num_timesteps)),
            total=self.noise_scheduler.num_timesteps,
            desc="Sampling",
        ):
            t_batch = torch.full((n,), t, device=self.device, dtype=torch.long)
            if context is not None and self.cfg_scale > 1.0:
                noise_cond = self.model(x, t_batch, context)
                noise_uncond = self.model(x, t_batch, null_context)
                noise_pred = noise_uncond + self.cfg_scale * (noise_cond - noise_uncond)
            else:
                noise_pred = self.model(x, t_batch, context)
            x = self.noise_scheduler.step(noise_pred, t, x)
        return x.clamp(-1, 1)

    def sample_and_save(self, prompt=None, path=None, num_samples=None):
        images = self.sample(prompt=prompt, num_samples=num_samples)
        if path is None:
            out_dir = Path(self.config.sampling.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / "samples.png"
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
        save_image(images * 0.5 + 0.5, path, nrow=int(len(images) ** 0.5))
        if prompt:
            print(f'  ✓ Samples for "{prompt}" saved → {path}')
        else:
            print(f"  ✓ Samples saved → {path}")
        return path


# ==============================================================================
# Trainer (with CFG training)
# ==============================================================================

class Trainer:
    def __init__(self, model, noise_scheduler, dataloader, config):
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
        self.use_text = config.model.context_dim > 0
        if self.use_text:
            self.text_encoder = FrozenCLIPTextEncoder().to(self.device)
            self.cfg_dropout = config.model.cfg_dropout
            self._null_emb = None

    def train(self, start_epoch=1):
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

    def _get_null_embedding(self, batch_size):
        if self._null_emb is None or self._null_emb.shape[0] != batch_size:
            self._null_emb = self.text_encoder.null_embedding(batch_size).to(self.device)
        return self._null_emb

    def _train_step(self, images, captions):
        images = images.to(self.device)
        batch_size = images.shape[0]

        context = None
        if self.use_text:
            with torch.no_grad():
                context = self.text_encoder.encode(captions).to(self.device)
            if self.cfg_dropout > 0:
                null_emb = self._get_null_embedding(batch_size)
                drop_mask = torch.rand(batch_size, device=self.device) < self.cfg_dropout
                drop_mask = drop_mask[:, None, None].expand_as(context)
                context = torch.where(drop_mask, null_emb, context)

        t = torch.randint(0, self.noise_scheduler.num_timesteps, (batch_size,), device=self.device)
        noise = torch.randn_like(images)
        x_noisy = self.noise_scheduler.add_noise(images, t, noise)
        noise_pred = self.model(x_noisy, t, context)
        loss = self.loss_fn(noise_pred, noise)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def _save_checkpoint(self, epoch):
        ckpt_dir = Path(self.config.training.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"ddpm_epoch_{epoch:04d}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
        print(f"  ✓ Checkpoint saved → {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        print(f"  ✓ Resumed from checkpoint → {path} (Epoch {epoch})")
        return epoch


# ==============================================================================
# Executable Entry Point
# ==============================================================================

def main() -> None:
    print("Initializing configuration...")
    config = DiffusionConfig()
    device = config.resolve_device()
    print(f"Device: {device}")

    model = UNet(config.model)
    noise_scheduler = NoiseScheduler(config.diffusion)
    dataloader = get_dataloader(config.data)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"UNet parameters: {param_count:.2f}M")

    print("\nStarting Training...")
    trainer = Trainer(model, noise_scheduler, dataloader, config)
    trainer.train()
    print("\nTraining complete.")

    print("\nGenerating Samples...")
    sampler = DDPMSampler(model, noise_scheduler, config)
    sampler.sample_and_save(
        prompt="a photo of a cat",
        path="outputs/cat_samples.png",
        num_samples=16,
    )
    sampler.sample_and_save(
        prompt="a photo of an airplane",
        path="outputs/airplane_samples.png",
        num_samples=16,
    )

if __name__ == "__main__":
    main()
