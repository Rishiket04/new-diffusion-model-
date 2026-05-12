"""
model.py — Full UNet assembled from building blocks.

Architecture
~~~~~~~~~~~~
::

    Input → init_conv
        ↓
    Encoder level 0:  n_res × ResBlock(+Attn)(+CrossAttn)  →  Downsample
    Encoder level 1:  n_res × ResBlock(+Attn)(+CrossAttn)  →  Downsample
       ...
    Encoder level L:  n_res × ResBlock(+Attn)(+CrossAttn)         (no downsample)
        ↓
    Bottleneck:  ResBlock → Attention → CrossAttn → ResBlock
        ↓
    Decoder level L:  (n_res+1) × (concat skip + ResBlock(+Attn)(+CrossAttn)) → Upsample
    Decoder level 1:  (n_res+1) × (concat skip + ResBlock(+Attn)(+CrossAttn)) → Upsample
    Decoder level 0:  (n_res+1) × (concat skip + ResBlock(+Attn)(+CrossAttn))
        ↓
    GroupNorm → SiLU → Conv → Output

Skip connection rule
~~~~~~~~~~~~~~~~~~~~
Every encoder output (ResBlock *and* Downsample) is pushed onto a stack.
The decoder pops from that stack in LIFO order.

For ``channel_mults=[1, 2], num_res_blocks=1`` the encoder produces:

    Level 0: ResBlock@16×16 → push skip[0] (32ch, 16×16)
             Downsample      → push skip[1] (32ch,  8×8)
    Level 1: ResBlock@8×8   → push skip[2] (64ch,  8×8)

Decoder pops in reverse, consuming all same-resolution skips *before*
upsampling:

    Level 1:  pop skip[2] (64ch, 8×8)  → ResBlock
              pop skip[1] (32ch, 8×8)  → ResBlock   (downsample skip)
              Upsample 8→16
    Level 0:  pop skip[0] (32ch, 16×16) → ResBlock

Every decoder level has ``n_res + 1`` blocks.  The "+1" absorbs the
Downsample skip from the level below.  Level 0 also has ``n_res + 1``
because ``init_conv`` output acts as the first skip (we push it too).

Text Conditioning (optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
When ``context_dim > 0`` in the config, cross-attention blocks are
inserted alongside self-attention blocks.  During forward pass,
an optional ``context`` tensor ``(B, seq_len, context_dim)`` from
a text encoder (e.g. CLIP) is passed through these layers.

If ``context`` is ``None``, the model behaves identically to the
unconditional version — cross-attention layers are simply skipped.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffusion.config import ModelConfig
from diffusion.unet.blocks import (
    SinusoidalTimeEmbedding,
    ResidualBlock,
    AttentionBlock,
    CrossAttentionBlock,
    Downsample,
    Upsample,
)


class UNet(nn.Module):
    """
    Noise-prediction UNet  ε_θ(x_t, t, context).

    Parameters
    ----------
    config : ModelConfig
        Comes from ``DiffusionConfig.model``.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        time_dim = config.time_emb_dim
        base_ch = config.base_channels
        ch_mults = config.channel_mults
        n_res = config.num_res_blocks
        attn_res = set(config.attention_resolutions)
        dropout = config.dropout
        n_levels = len(ch_mults)
        context_dim = config.context_dim   # 0 = unconditional

        # ── Time embedding ───────────────────────────────────────────
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)

        # ── Initial projection ───────────────────────────────────────
        self.init_conv = nn.Conv2d(
            config.in_channels, base_ch, kernel_size=3, padding=1
        )

        # ──────────────────────────────────────────────────────────────
        #  Encoder
        # ──────────────────────────────────────────────────────────────
        #  We use a *flat* ModuleList.  Each entry is a ModuleList
        #  [ResidualBlock, (optional) AttentionBlock,
        #   (optional) CrossAttentionBlock] or [Downsample].
        #  After each entry, we push the output onto the skip stack.
        # ──────────────────────────────────────────────────────────────
        self.input_blocks = nn.ModuleList()
        skip_channels: list[int] = []
        ch = base_ch

        # Push init_conv output as the very first skip connection.
        skip_channels.append(ch)

        for level in range(n_levels):
            out_ch = base_ch * ch_mults[level]
            for _ in range(n_res):
                layers = nn.ModuleList([
                    ResidualBlock(ch, out_ch, time_dim, dropout),
                ])
                if level in attn_res:
                    layers.append(AttentionBlock(out_ch))
                    if context_dim > 0:
                        layers.append(CrossAttentionBlock(out_ch, context_dim))
                self.input_blocks.append(layers)
                ch = out_ch
                skip_channels.append(ch)
            # Downsample (except at last level).
            if level < n_levels - 1:
                self.input_blocks.append(
                    nn.ModuleList([Downsample(ch)])
                )
                skip_channels.append(ch)

        # ── Bottleneck ───────────────────────────────────────────────
        self.mid_res1 = ResidualBlock(ch, ch, time_dim, dropout)
        self.mid_attn = AttentionBlock(ch)
        self.mid_cross_attn = (
            CrossAttentionBlock(ch, context_dim) if context_dim > 0 else None
        )
        self.mid_res2 = ResidualBlock(ch, ch, time_dim, dropout)

        # ──────────────────────────────────────────────────────────────
        #  Decoder
        # ──────────────────────────────────────────────────────────────
        #  Mirrors the encoder.  Each decoder level has ``n_res + 1``
        #  ResBlocks (the "+1" absorbs the downsample or init_conv skip).
        #  Upsamples sit between levels.
        # ──────────────────────────────────────────────────────────────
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
                # Append upsample to the *last* block of this level
                # (except at level 0).
                if i == n_res and level > 0:
                    layers.append(Upsample(out_ch))
                self.output_blocks.append(layers)
                ch = out_ch

        assert len(skip_channels) == 0, (
            f"Bug: {len(skip_channels)} skip channels unconsumed"
        )

        # ── Final projection ─────────────────────────────────────────
        self.final_norm = nn.GroupNorm(min(32, ch), ch)
        self.final_conv = nn.Conv2d(
            ch, config.out_channels, kernel_size=3, padding=1
        )

    # ── Forward ──────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict noise ε_θ(x_t, t, context).

        Parameters
        ----------
        x       : (B, C, H, W) — noisy image x_t.
        t       : (B,)          — integer timesteps.
        context : (B, seq_len, context_dim) or None — text embeddings.

        Returns
        -------
        (B, C, H, W) — predicted noise.
        """
        t_emb = self.time_embedding(t)
        h = self.init_conv(x)

        # ── Encoder ──────────────────────────────────────────────────
        skips: list[torch.Tensor] = [h]     # init_conv is skip #0
        for layers in self.input_blocks:
            if isinstance(layers[0], Downsample):
                h = layers[0](h)
            else:
                h = layers[0](h, t_emb)       # ResidualBlock
                for extra in layers[1:]:       # optional Attn / CrossAttn
                    if isinstance(extra, CrossAttentionBlock):
                        if context is not None:
                            h = extra(h, context)
                    else:
                        h = extra(h)
            skips.append(h)

        # ── Bottleneck ───────────────────────────────────────────────
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        if self.mid_cross_attn is not None and context is not None:
            h = self.mid_cross_attn(h, context)
        h = self.mid_res2(h, t_emb)

        # ── Decoder ──────────────────────────────────────────────────
        for layers in self.output_blocks:
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            h = layers[0](h, t_emb)           # ResidualBlock
            for extra in layers[1:]:
                if isinstance(extra, CrossAttentionBlock):
                    if context is not None:
                        h = extra(h, context)
                elif isinstance(extra, AttentionBlock):
                    h = extra(h)
                elif isinstance(extra, Upsample):
                    h = extra(h)

        # ── Output ───────────────────────────────────────────────────
        h = F.silu(self.final_norm(h))
        return self.final_conv(h)
