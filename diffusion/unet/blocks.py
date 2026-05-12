"""
blocks.py — Reusable building blocks for the UNet.

Each class is a small, single-responsibility ``nn.Module``:

* ``SinusoidalTimeEmbedding`` — timestep → vector
* ``ResidualBlock``           — core feature-extraction unit
* ``AttentionBlock``          — single-head self-attention
* ``Downsample`` / ``Upsample`` — resolution changes
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────
#  Time Embedding
# ─────────────────────────────────────────────────────────────────────────


class SinusoidalTimeEmbedding(nn.Module):
    """
    Map an integer timestep to a dense vector via sinusoidal encoding,
    then project through a 2-layer MLP.

    Shape: (B,) → (B, time_emb_dim)
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        t : (B,) integer timesteps.

        Returns
        -------
        (B, dim) time embedding vectors.
        """
        half_dim = self.dim // 2
        emb = math.log(10_000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # (B, dim)
        return self.mlp(emb)


# ─────────────────────────────────────────────────────────────────────────
#  Residual Block
# ─────────────────────────────────────────────────────────────────────────


class ResidualBlock(nn.Module):
    """
    Two-conv residual block with time-embedding injection.

    ``x → GroupNorm → SiLU → Conv → (+= time_proj) → GroupNorm → SiLU → Dropout → Conv → (+= skip)``

    If ``in_channels != out_channels`` a 1×1 conv is used for the skip.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.time_proj = nn.Linear(time_emb_dim, out_channels)

        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        # Skip connection (identity or 1×1 conv).
        if in_channels == out_channels:
            self.skip_conv = nn.Identity()
        else:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x     : (B, C_in, H, W)
        t_emb : (B, time_emb_dim)

        Returns
        -------
        (B, C_out, H, W)
        """
        h = self.conv1(F.silu(self.norm1(x)))

        # Inject time information.
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]

        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip_conv(x)


# ─────────────────────────────────────────────────────────────────────────
#  Self-Attention
# ─────────────────────────────────────────────────────────────────────────


class AttentionBlock(nn.Module):
    """
    Single-head self-attention over the spatial dimensions.

    Applied after GroupNorm; uses a residual connection.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C, H, W)

        Returns
        -------
        (B, C, H, W)
        """
        B, C, H, W = x.shape
        h = self.norm(x)

        qkv = self.qkv(h).reshape(B, 3, C, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # each (B, C, HW)

        # Scaled dot-product attention.
        scale = C ** -0.5
        attn = torch.bmm(q.permute(0, 2, 1), k) * scale  # (B, HW, HW)
        attn = F.softmax(attn, dim=-1)

        h = torch.bmm(v, attn.permute(0, 2, 1))  # (B, C, HW)
        h = h.reshape(B, C, H, W)
        return x + self.proj_out(h)


# ─────────────────────────────────────────────────────────────────────────
#  Cross-Attention (text conditioning)
# ─────────────────────────────────────────────────────────────────────────


class CrossAttentionBlock(nn.Module):
    """
    Cross-attention: image features attend to text embeddings.

    Queries come from the spatial feature map, keys and values come
    from the text encoder output (context).
    """

    def __init__(self, channels: int, context_dim: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Linear(context_dim, channels)
        self.v_proj = nn.Linear(context_dim, channels)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x       : (B, C, H, W) — spatial feature map.
        context : (B, seq_len, context_dim) — text embeddings.

        Returns
        -------
        (B, C, H, W)
        """
        B, C, H, W = x.shape
        h = self.norm(x)

        q = self.q_proj(h).reshape(B, C, H * W)   # (B, C, HW)
        k = self.k_proj(context).permute(0, 2, 1)  # (B, C, seq_len)
        v = self.v_proj(context).permute(0, 2, 1)  # (B, C, seq_len)

        scale = C ** -0.5
        attn = torch.bmm(q.permute(0, 2, 1), k) * scale  # (B, HW, seq_len)
        attn = F.softmax(attn, dim=-1)

        h = torch.bmm(v, attn.permute(0, 2, 1))  # (B, C, HW)
        h = h.reshape(B, C, H, W)
        return x + self.proj_out(h)


# ─────────────────────────────────────────────────────────────────────────
#  Down / Up sampling
# ─────────────────────────────────────────────────────────────────────────


class Downsample(nn.Module):
    """Halve spatial resolution with a strided convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Double spatial resolution: nearest-neighbour upsample → conv."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)
