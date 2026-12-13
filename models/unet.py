"""
models/unet.py
U-Net for scene-level CHL field reconstruction, built on segmentation_models_pytorch.

Uses ResNet-18 encoder (no pretrained weights).

Spatial dims
------------
  Original lake bbox : (H_ORIG, W_ORIG)
  Padded for U-Net   : (H_PAD, W_PAD)   — both multiples of 32 (ResNet stride)
  Output is cropped  : (H_ORIG, W_ORIG)

Configs (channel counts)
-------
  C1 : n_in=9   sparse station context + static + time  (no satellite)
  C2 : n_in=9   bias-corrected GOCI + static + time
  C3 : n_in=11  bias-corrected GOCI + static + time + sparse station context
  C4 : n_in=11+4*W_LOOKBACK  C3 + W prior GOCI frames (2ch each)
       + W prior neighbour-station lag frames (2ch each); unified W look-back

Loss:
  L_direct : weighted Huber at station pixels (always)
  L_grad   : spatial gradient consistency with valid GOCI pixels (C2/C3/C4 only)
             GOCI absolute values are biased, but spatial gradients encode real
             bloom structure → supervise ∇pred ≈ ∇goci over valid-pixel pairs.
"""
from __future__ import annotations

from dataset.scene import H_ORIG, W_ORIG

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class UNet(nn.Module):
    """
    ResNet-18 encoder U-Net (smp default decoder).

    Parameters
    ----------
    n_in  : input channels  (9 for C2, 11 for C3)
    """

    def __init__(self, n_in: int = 9, encoder: str = "mobilenet_v2") -> None:
        super().__init__()
        self._model = smp.Unet(
            encoder_name=encoder,
            encoder_weights=None,     # no pretrained weights — custom domain
            in_channels=n_in,
            classes=1,
            activation=None,          # linear output; we predict log1p(CHL)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_in, H_PAD, W_PAD)
        out = self._model(x)              # (B, 1, H_PAD, W_PAD)
        return out[:, :, :H_ORIG, :W_ORIG]  # (B, 1, H_ORIG, W_ORIG)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# Sobel kernels for centred gradient vectors (registered lazily per-device)
_SOBEL_KX = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
_SOBEL_KY = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)


def goci_gradient_loss(pred: torch.Tensor, x: torch.Tensor,
                       mode: str = "mse") -> torch.Tensor:
    """
    Spatial gradient consistency between predicted field and GOCI.
    Only computed where GOCI coverage is valid.

    pred : (B, 1, H, W)  predicted log1p(CHL) field
    x    : (B, n, H, W)  input tensor; ch0=GOCI(log1p or goci_norm), ch1=valid mask
    mode :
      "mse"    — raw magnitude MSE of forward-difference gradients (legacy;
                 UNIT-MISMATCHED because pred is in log1p space and goci_norm is in
                 scene z-score space → distorts field, hurts station accuracy).
      "cosine" — SCALE-FREE direction loss: 1 − cos(∇pred, ∇goci) over valid pixels
                 with non-trivial GOCI gradient. Level-invariant: aligns field shape
                 without inflating gradient magnitude.

    Returns a scalar tensor.  C1 (all-zero mask) → 0.
    """
    H, W = pred.shape[2], pred.shape[3]
    goci = x[:, 0:1, :H, :W]
    mask = x[:, 1:2, :H, :W]

    if mode == "mse":
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        goci_dx = goci[:, :, :, 1:] - goci[:, :, :, :-1]
        mask_dx = mask[:, :, :, 1:] * mask[:, :, :, :-1]

        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        goci_dy = goci[:, :, 1:, :] - goci[:, :, :-1, :]
        mask_dy = mask[:, :, 1:, :] * mask[:, :, :-1, :]

        n_x = mask_dx.sum().clamp(min=1.0)
        n_y = mask_dy.sum().clamp(min=1.0)
        loss_x = ((pred_dx - goci_dx).pow(2) * mask_dx).sum() / n_x
        loss_y = ((pred_dy - goci_dy).pow(2) * mask_dy).sum() / n_y
        valid_frac = ((mask_dx.sum() + mask_dy.sum()) /
                      (mask_dx.numel() + mask_dy.numel())).detach()
        return (loss_x + loss_y) * 0.5 * valid_frac

    if mode == "cosine":
        kx = _SOBEL_KX.to(pred.device, pred.dtype)
        ky = _SOBEL_KY.to(pred.device, pred.dtype)
        gx_p = F.conv2d(pred, kx, padding=1); gy_p = F.conv2d(pred, ky, padding=1)
        gx_g = F.conv2d(goci, kx, padding=1); gy_g = F.conv2d(goci, ky, padding=1)

        # Fully-valid interior pixels (all 3×3 neighbours valid)
        interior = (F.conv2d(mask, torch.ones_like(kx), padding=1) >= 8.5).float()
        mag_g = torch.sqrt(gx_g * gx_g + gy_g * gy_g + 1e-8)
        # Only supervise where GOCI gradient direction is well-defined
        w = interior * (mag_g > 0.05).float()

        dot = gx_p * gx_g + gy_p * gy_g
        cos = dot / (torch.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-8) * mag_g)
        denom = w.sum().clamp(min=1.0)
        return ((1.0 - cos) * w).sum() / denom

    raise ValueError(f"unknown gradient-loss mode: {mode!r}")


def _cosine_grad_per_sample(pred: torch.Tensor, sat: torch.Tensor,
                            mask: torch.Tensor) -> torch.Tensor:
    """Per-sample (B,) scale-free 1-cos(∇pred, ∇sat) over fully-valid interior pixels with a
    well-defined satellite gradient. Same math as goci_gradient_loss(mode='cosine') but NOT
    pooled across the batch, so each sample's loss can be reliability-weighted."""
    kx = _SOBEL_KX.to(pred.device, pred.dtype)
    ky = _SOBEL_KY.to(pred.device, pred.dtype)
    gx_p = F.conv2d(pred, kx, padding=1); gy_p = F.conv2d(pred, ky, padding=1)
    gx_s = F.conv2d(sat, kx, padding=1);  gy_s = F.conv2d(sat, ky, padding=1)
    interior = (F.conv2d(mask, torch.ones_like(kx), padding=1) >= 8.5).float()
    mag_s = torch.sqrt(gx_s * gx_s + gy_s * gy_s + 1e-8)
    w = interior * (mag_s > 0.05).float()
    cos = (gx_p * gx_s + gy_p * gy_s) / (
        torch.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-8) * mag_s)
    num = ((1.0 - cos) * w).sum(dim=(1, 2, 3))
    den = w.sum(dim=(1, 2, 3)).clamp(min=1.0)
    return num / den                                  # (B,)


def gated_grad_loss(pred: torch.Tensor, x: torch.Tensor,
                    w_goci: torch.Tensor, w_olci: torch.Tensor,
                    olci_ch: int | None = None) -> torch.Tensor:
    """Per-satellite reliability-gated gradient-consistency loss.

    Supervises the predicted field's gradient direction toward EACH satellite, weighted per
    scene by that satellite's station-agreement gate w_{k,t}=max(0, r_{k,t}) (scripts/
    precompute_rt.py). Two disagreeing satellites are handled by independent per-sensor,
    per-scene weighting rather than a fixed fusion.

    pred    : (B, 1, H, W) predicted log1p(CHL) field
    x       : (B, n, H, W) input tensor; GOCI value/mask at ch 0/1
    w_goci  : (B,) per-sample gate for GOCI  = max(0, r_goci,t)
    w_olci  : (B,) per-sample gate for OLCI  = max(0, r_olci,t)
    olci_ch : channel index of OLCI value (mask = olci_ch+1); None if config has no OLCI (C1)
    Returns scalar mean_b [ w_goci_b * Lg_b + w_olci_b * Lo_b ].  All-zero gates -> 0.
    """
    H, W = pred.shape[2], pred.shape[3]
    Lg = _cosine_grad_per_sample(pred, x[:, 0:1, :H, :W], x[:, 1:2, :H, :W])
    total = w_goci * Lg
    if olci_ch is not None:
        oc = olci_ch
        Lo = _cosine_grad_per_sample(pred, x[:, oc:oc + 1, :H, :W], x[:, oc + 1:oc + 2, :H, :W])
        total = total + w_olci * Lo
    return total.mean()
