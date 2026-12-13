"""
models/perceiver.py
Perceiver IO field reconstruction using the OFFICIAL PerceiverIO transformer core
vendored from lucidrains/perceiver-pytorch (models/perceiver_official/), instead
of the earlier from-scratch perceiver_field.py.

Pipeline (unchanged data contract):
  x (B, n_in, H_PAD, W_PAD) --patchify 16x16--> (B, 252, patch_dim)
    --linear+pos--> data tokens (B, 252, dim)
  query coords (B, M, 2) = normalized (lat, lon)  --linear--> (B, M, queries_dim)
  official PerceiverIO(data, queries=q) --> (B, M, 1)  log1p(CHL)

Configs C1/C2/C3/C4 = n_in 9/9/11/15 (same as U-Net). Loss: Huber at station pixels.
"""
from __future__ import annotations

from dataset.scene import H_PAD, W_PAD

import torch
import torch.nn as nn

from models.perceiver_official.perceiver_io import PerceiverIO
PATCH = 16


class PerceiverBaseline(nn.Module):
    def __init__(self, n_in: int = 9, dim: int = 256, queries_dim: int = 256,
                 depth: int = 2, num_latents: int = 256, latent_dim: int = 256,
                 latent_heads: int = 8, cross_heads: int = 1):
        super().__init__()
        n_patch = (H_PAD // PATCH) * (W_PAD // PATCH)      # 14*18 = 252
        patch_dim = n_in * PATCH * PATCH
        self.patch_embed = nn.Sequential(nn.Linear(patch_dim, dim), nn.LayerNorm(dim))
        self.patch_pos = nn.Parameter(torch.randn(1, n_patch, dim) * 0.02)
        self.query_embed = nn.Sequential(nn.Linear(2, queries_dim), nn.LayerNorm(queries_dim))
        self.perceiver = PerceiverIO(
            depth=depth, dim=dim, queries_dim=queries_dim, logits_dim=1,
            num_latents=num_latents, latent_dim=latent_dim,
            cross_heads=cross_heads, latent_heads=latent_heads,
            weight_tie_layers=False, decoder_ff=True,
        )

    def _patchify(self, x):
        B, C, H, W = x.shape
        p = PATCH; h, w = H // p, W // p
        x = x.reshape(B, C, h, p, w, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, h * w, C * p * p)

    def forward(self, x: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        data = self.patch_embed(self._patchify(x)) + self.patch_pos   # (B, 252, dim)
        q = self.query_embed(queries)                                 # (B, M, queries_dim)
        return self.perceiver(data, queries=q)                        # (B, M, 1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
