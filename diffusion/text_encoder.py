"""
text_encoder.py — Frozen CLIP text encoder for conditioning.

Wraps a HuggingFace ``CLIPTextModel`` so the rest of the codebase only
sees ``encode(prompt) → (1, seq_len, context_dim)`` tensors.

The encoder weights are **never trained** — gradients are disabled.
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from transformers import CLIPTextModel, CLIPTokenizer


class FrozenCLIPTextEncoder(nn.Module):
    """
    Frozen CLIP text encoder.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier, e.g. ``"openai/clip-vit-base-patch32"``.
    max_length : int
        Maximum token sequence length (CLIP default is 77).

    Attributes
    ----------
    context_dim : int
        Dimensionality of the output embeddings (512 for ViT-B/32).
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        max_length: int = 77,
    ) -> None:
        super().__init__()
        self.max_length = max_length

        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.model = CLIPTextModel.from_pretrained(model_name)

        # Freeze everything — we never train the text encoder.
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.context_dim = self.model.config.hidden_size  # 512 for ViT-B/32

    # ── Public API ───────────────────────────────────────────────────

    @torch.no_grad()
    def forward(self, prompts: str | List[str]) -> torch.Tensor:
        """
        Encode one or more text prompts.

        Parameters
        ----------
        prompts : str or list of str

        Returns
        -------
        (B, seq_len, context_dim) tensor of text embeddings.
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        )

        # Move token IDs to same device as model.
        input_ids = tokens.input_ids.to(self.model.device)
        attention_mask = tokens.attention_mask.to(self.model.device)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # last_hidden_state: (B, seq_len, context_dim)
        return outputs.last_hidden_state

    def encode(self, prompts: str | List[str]) -> torch.Tensor:
        """Alias for ``forward``."""
        return self.forward(prompts)

    def null_embedding(self, batch_size: int = 1) -> torch.Tensor:
        """
        Return the embedding of an empty string — used as the
        unconditional input for classifier-free guidance.
        """
        return self.forward([""] * batch_size)
