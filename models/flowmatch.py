"""
models/flowmatch.py
Conditional Flow Matching for lake CHL field reconstruction.

Pixel-space rectified flow: x₀~N(0,I) → x₁=GOCI field, via straight-line ODE.
Station observations condition the velocity network via cross-attention.

Architecture: VelocityUNet (3-level U-Net with FiLM time + cross-attn conditioning).
  C2: x_t + GOCI (3ch, single satellite);  C3: + OLCI (5ch, two-satellite);  C4: + prev GOCI (7ch).

Loss: MSE(v_pred, x₁−x₀) + L_station anchor.
Inference: Euler ODE with n_steps steps (x₀~N → x₁ prediction).

Note: torchcfm is NOT required. Rectified flow is implemented inline.
      To use torchcfm: `from torchcfm.conditional_flow_matching import ConditionalFlowMatcher`
      and replace `sample_flow` with `FM.sample_location_and_conditional_flow(x0, x1)`.
"""
from __future__ import annotations


import torch
import torch.nn as nn

from models.ldm import (
    GOCIDiffDataset,
    _SinusoidalEmb, _ResFilm, _CrossAttn,
    D_TOKEN,
)

# Re-export for run script convenience
__all__ = ["VelocityUNet", "sample_flow", "euler_integrate", "GOCIDiffDataset"]

# Channel counts for VelocityUNet input (x_t + satellite features).
# C2 = x_t + GOCI(2) = 3 (single satellite); C3 = + OLCI(2) = 5 (two-satellite); C4 = + prev GOCI(2) = 7.
FM_N_IN = {"C2": 3, "C3": 5, "C4": 7}


def sample_flow(
    x1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample (t, x_t, u_t) for rectified flow training.

    x1 : (B, C, H, W) — clean target (bias-corrected GOCI field)
    Returns:
      t   : (B,) uniform in [0, 1]
      x_t : (B, C, H, W) interpolated sample
      u_t : (B, C, H, W) target velocity = x1 − x0  (constant along trajectory)
    """
    x0  = torch.randn_like(x1)
    t   = torch.rand(x1.shape[0], device=x1.device)
    tv  = t.view(-1, 1, 1, 1)
    x_t = (1 - tv) * x0 + tv * x1
    u_t = x1 - x0
    return t, x_t, u_t


@torch.no_grad()
def euler_integrate(
    model:      nn.Module,
    ctx_tokens: torch.Tensor,
    x_shape:    tuple,
    goci_feat:  torch.Tensor | None = None,
    n_steps:    int = 20,
    device:     str = "cpu",
) -> torch.Tensor:
    """
    Euler ODE integration from x₀~N(0,I) to x₁ (generated GOCI field).

    ctx_tokens : (B, n_ctx, D_TOKEN)
    goci_feat  : (B, n_goci_ch, H_PAD, W_PAD) — for C3/C4 (None for C2)
    Returns    : (B, 1, H_PAD, W_PAD) predicted field
    """
    model.eval()
    x = torch.randn(x_shape, device=device)
    dt = 1.0 / n_steps

    for step in range(n_steps):
        t_now = step * dt
        t_batch = torch.full((x_shape[0],), t_now, device=device)

        if goci_feat is not None:
            x_in = torch.cat([x, goci_feat.to(device)], dim=1)
        else:
            x_in = x

        v = model(x_in, t_batch, ctx_tokens)
        x = x + v * dt

    return x


# ── Velocity U-Net ────────────────────────────────────────────────────────────

class VelocityUNet(nn.Module):
    """
    3-level U-Net velocity predictor for pixel-space flow matching.

    Input   : (B, n_in, H_PAD, W_PAD) — x_t optionally concatenated with GOCI channels
    Time    : (B,) float in [0, 1] — FiLM modulation at every ResBlock
    Stations: (B, n_ctx, D_TOKEN) — cross-attention at bottleneck (28×36)
    Output  : (B, 1, H_PAD, W_PAD) — predicted velocity field
    """

    def __init__(
        self,
        n_in:   int = 1,
        d_time: int = 128,
        d_ctx:  int = D_TOKEN,
        width:  int = 32,
    ) -> None:
        super().__init__()
        w = width
        self.d_time = d_time

        # Time embedding (float t ∈ [0,1] → sinusoidal → MLP)
        self.time_emb = nn.Sequential(
            _SinusoidalEmb(d_time),
            nn.Linear(d_time, d_time * 4), nn.GELU(),
            nn.Linear(d_time * 4, d_time),
        )

        # Context token projection (for cross-attention at bottleneck)
        self.ctx_proj = nn.Linear(d_ctx, w * 8)

        # Lift
        self.lift = nn.Conv2d(n_in, w, 1)

        # Encoder (3 levels, each stride-2 → H_PAD/8=28, W_PAD/8=36 at level 3)
        self.e1    = _ResFilm(w,    w,    d_time)   # (w,   H_PAD, W_PAD)
        self.down1 = nn.MaxPool2d(2)
        self.e2    = _ResFilm(w,    w*2,  d_time)   # (2w,  112, 144)
        self.down2 = nn.MaxPool2d(2)
        self.e3    = _ResFilm(w*2,  w*4,  d_time)   # (4w,   56,  72)
        self.down3 = nn.MaxPool2d(2)

        # Bottleneck at (8w, 28, 36) with cross-attention
        self.bot   = _ResFilm(w*4,  w*8,  d_time)   # (8w,  28, 36)
        self.cattn = _CrossAttn(w*8, w*8, n_heads=4)

        # Decoder with skip connections
        self.up3   = nn.ConvTranspose2d(w*8, w*4, 2, stride=2)
        self.d3    = _ResFilm(w*8,  w*4,  d_time)   # (4w,  56, 72)   — cat e3
        self.up2   = nn.ConvTranspose2d(w*4, w*2, 2, stride=2)
        self.d2    = _ResFilm(w*4,  w*2,  d_time)   # (2w, 112,144)   — cat e2
        self.up1   = nn.ConvTranspose2d(w*2, w,   2, stride=2)
        self.d1    = _ResFilm(w*2,  w,    d_time)   # (w,  H_PAD,W_PAD)   — cat e1

        # Output head → velocity (1 channel)
        self.head = nn.Sequential(
            nn.GroupNorm(min(8, w), w), nn.SiLU(),
            nn.Conv2d(w, 1, 1),
        )

    def forward(
        self,
        x:          torch.Tensor,   # (B, n_in, H_PAD, W_PAD)
        t:          torch.Tensor,   # (B,) float in [0, 1]
        ctx_tokens: torch.Tensor,   # (B, n_ctx, D_TOKEN)
    ) -> torch.Tensor:
        t_emb = self.time_emb(t * 999)                        # scale to ~DDPM range
        ctx   = self.ctx_proj(ctx_tokens)

        h = self.lift(x)
        h1 = self.e1(h,             t_emb)
        h2 = self.e2(self.down1(h1), t_emb)
        h3 = self.e3(self.down2(h2), t_emb)
        hb = self.bot(self.down3(h3), t_emb)
        hb = self.cattn(hb, ctx)

        h = self.d3(torch.cat([self.up3(hb), h3], dim=1), t_emb)
        h = self.d2(torch.cat([self.up2(h),  h2], dim=1), t_emb)
        h = self.d1(torch.cat([self.up1(h),  h1], dim=1), t_emb)
        return self.head(h)    # (B, 1, H_PAD, W_PAD)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
