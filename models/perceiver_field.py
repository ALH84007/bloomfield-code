"""
models/perceiver_field.py
Perceiver IO for lake CHL field reconstruction (Aurora-validated architecture).

Self-contained implementation — does NOT require perceiver-pytorch.

Architecture (Jaegle et al., 2021 + Aurora-style adaptation):
  PatchEmbed  : (B, n_in, H_PAD, W_PAD) → (B, 252, d_model)  via 16×16 patches
  Perceiver   : 252 input tokens → n_latent=256 latent vectors → output at query positions
  Queries     : normalized (lat, lon) coordinates for each output position

At training  : query = (lat_n, lon_n) of the single target station  → (B, 1, 1)
At inference : query = all 28,174 lake pixel coordinates → (B, n_lake, 1)

Configs: C1 / C2 / C3 / C4 — same channel counts as U-Net (n_in = 9/9/11/13).
Loss: L_direct = Huber at station pixels (identical to U-Net).
"""
from __future__ import annotations

from dataset.scene import H_PAD, W_PAD

import torch
import torch.nn as nn
import torch.nn.functional as F
PATCH_SIZE      = 16    # H_PAD/16=14, W_PAD/16=18  →  14×18=252 patches


# ── Building blocks ──────────────────────────────────────────────────────────

class _CrossAttention(nn.Module):
    def __init__(self, q_dim: int, kv_dim: int, n_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        assert q_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = q_dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj  = nn.Linear(q_dim,  q_dim,  bias=False)
        self.kv_proj = nn.Linear(kv_dim, 2 * q_dim, bias=False)
        self.out     = nn.Linear(q_dim,  q_dim,  bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        B, Nq, _ = q.shape
        B, Nkv, _ = kv.shape
        H = self.n_heads
        D = self.head_dim

        Q = self.q_proj(q).reshape(B, Nq, H, D).transpose(1, 2)
        KV = self.kv_proj(kv).reshape(B, Nkv, 2, H, D).permute(2, 0, 3, 1, 4)
        K, V = KV[0], KV[1]

        attn = (Q @ K.transpose(-2, -1)) * self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))
        out  = (attn @ V).transpose(1, 2).reshape(B, Nq, H * D)
        return self.out(out)


class _FFN(nn.Module):
    def __init__(self, d: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d * mult), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * mult, d)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _PerceiverBlock(nn.Module):
    """Cross-attention + self-attention block for the latent array."""

    def __init__(
        self,
        d_latent:  int,
        d_input:   int,
        n_cross:   int = 1,
        n_self:    int = 6,
        n_heads:   int = 8,
        dropout:   float = 0.0,
    ):
        super().__init__()
        # Cross-attention: latent ← input tokens
        self.cross_ln  = nn.LayerNorm(d_latent)
        self.input_ln  = nn.LayerNorm(d_input)
        self.cross_attn = _CrossAttention(d_latent, d_input, n_heads=n_cross, dropout=dropout)
        self.cross_ffn  = _FFN(d_latent, dropout=dropout)
        self.cross_ffn_ln = nn.LayerNorm(d_latent)

        # Self-attention layers over the latent array
        self.self_layers = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(d_latent),
                _CrossAttention(d_latent, d_latent, n_heads=n_heads, dropout=dropout),
                nn.LayerNorm(d_latent),
                _FFN(d_latent, dropout=dropout),
            ])
            for _ in range(n_self)
        ])

    def forward(self, latents: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        # Cross-attention
        x = latents + self.cross_attn(self.cross_ln(latents), self.input_ln(inputs))
        x = x + self.cross_ffn(self.cross_ffn_ln(x))
        # Self-attention
        for ln1, sa, ln2, ffn in self.self_layers:
            x = x + sa(ln1(x), ln1(x))
            x = x + ffn(ln2(x))
        return x


# ── Main model ───────────────────────────────────────────────────────────────

class PerceiverFieldRecon(nn.Module):
    """
    Perceiver IO for spatiotemporal CHL field reconstruction.

    Parameters
    ----------
    n_in        : input channels (9/9/11/13 for C1/C2/C3/C4)
    patch_size  : spatial patch size (default 16)
    n_latent    : number of latent vectors (default 256)
    d_latent    : latent dimension (default 256)
    d_query     : query coordinate dimension (default 2 = lat, lon)
    depth       : number of cross-attn+self-attn blocks
    n_self      : self-attention layers per block
    n_heads     : heads for latent self-attention
    """

    def __init__(
        self,
        n_in:       int = 9,
        patch_size: int = PATCH_SIZE,
        n_latent:   int = 256,
        d_latent:   int = 256,
        d_query:    int = 2,
        depth:      int = 2,
        n_self:     int = 6,
        n_heads:    int = 8,
        dropout:    float = 0.0,
    ) -> None:
        super().__init__()
        self.n_latent   = n_latent
        self.d_latent   = d_latent
        self.patch_size = patch_size

        H_patches = H_PAD // patch_size    # 14
        W_patches = W_PAD // patch_size    # 18
        n_patches = H_patches * W_patches  # 252
        patch_dim = n_in * patch_size * patch_size

        # Patch embedding: flatten + linear + LayerNorm
        self.patch_embed = nn.Sequential(
            nn.Linear(patch_dim, d_latent),
            nn.LayerNorm(d_latent),
        )

        # Learnable patch positional embeddings
        self.patch_pos = nn.Parameter(torch.randn(1, n_patches, d_latent) * 0.02)

        # Learnable latent array
        self.latents = nn.Parameter(torch.randn(1, n_latent, d_latent) * 0.02)

        # Perceiver blocks (cross-attn input→latent + self-attn over latents)
        self.blocks = nn.ModuleList([
            _PerceiverBlock(
                d_latent=d_latent,
                d_input=d_latent,
                n_cross=1,
                n_self=n_self,
                n_heads=n_heads,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        # Query projection: coord (d_query) → d_latent
        self.query_proj = nn.Sequential(
            nn.Linear(d_query, d_latent),
            nn.LayerNorm(d_latent),
        )

        # Decoder cross-attention: queries ← latents
        self.dec_ln   = nn.LayerNorm(d_latent)
        self.dec_attn = _CrossAttention(d_latent, d_latent, n_heads=1, dropout=dropout)
        self.dec_ffn  = _FFN(d_latent, dropout=dropout)
        self.dec_ffn_ln = nn.LayerNorm(d_latent)

        # Output head: d_latent → 1 (CHL prediction)
        self.out_head = nn.Linear(d_latent, 1)

    # -------------------------------------------------------------------------

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (B, n_patches, C*p*p)."""
        B, C, H, W = x.shape
        p = self.patch_size
        h, w = H // p, W // p
        x = x.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5)       # (B, h, w, C, p, p)
        return x.reshape(B, h * w, C * p * p)  # (B, n_patches, patch_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Image (B, n_in, H_PAD, W_PAD) → latent array (B, n_latent, d_latent)."""
        patches = self._patchify(x)                      # (B, 252, patch_dim)
        tokens  = self.patch_embed(patches) + self.patch_pos  # (B, 252, d_latent)

        lat = self.latents.expand(x.shape[0], -1, -1)   # (B, n_latent, d_latent)
        for block in self.blocks:
            lat = block(lat, tokens)
        return lat   # (B, n_latent, d_latent)

    def decode(self, latents: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """
        latents : (B, n_latent, d_latent)
        queries : (B, n_q, d_query)  — normalized (lat, lon) coordinates
        Returns : (B, n_q, 1)
        """
        q = self.query_proj(queries)                       # (B, n_q, d_latent)
        q = q + self.dec_attn(self.dec_ln(q), latents)
        q = q + self.dec_ffn(self.dec_ffn_ln(q))
        return self.out_head(q)                            # (B, n_q, 1)

    def forward(self, x: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        """
        x       : (B, n_in, H_PAD, W_PAD)
        queries : (B, n_q, 2)  normalized (lat, lon) per output position
        Returns : (B, n_q, 1)  predicted log1p(CHL) at each queried location
        """
        lat = self.encode(x)
        return self.decode(lat, queries)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
