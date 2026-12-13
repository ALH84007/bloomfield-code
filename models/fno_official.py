"""
models/fno_official.py
FNO via the OFFICIAL neuraloperator library (`neuralop.models.FNO`, v2.0.0),
which is the current official implementation of Li et al. (Fourier Neural
Operator, ICLR'21). The historical zongyi-li/fourier_neural_operator repo now
redirects to this `neuralop` package, so this is the canonical upstream.

Thin adapter only (no architecture changes): maps our padded (B, n_in, H_PAD, W_PAD)
grid to a single-channel field, cropped back to the lake grid (H_ORIG, W_ORIG). Keeps
the exact constructor signature of the earlier from-scratch models.fno.FNO2d
so the run script (scripts/run_fno.py) is a drop-in swap.

FFT inside the official SpectralConv requires float32; we disable autocast
internally so it is safe under the bf16 autocast used by the training loop.

Provenance: pip `neuraloperator==2.0.0` (installed --no-deps to preserve
torch 2.12.1; extra deps: tensorly, tensorly-torch, opt_einsum).
"""
from __future__ import annotations

from dataset.scene import H_ORIG, W_ORIG

import torch
import torch.nn as nn

from neuralop.models import FNO


class FNO2d(nn.Module):
    """Official neuralop FNO wrapped to the project's FNO2d interface."""

    def __init__(self, n_in: int = 9, width: int = 32, depth: int = 4,
                 modes1: int = 16, modes2: int = 16) -> None:
        super().__init__()
        self.net = FNO(
            n_modes=(modes1, modes2),
            in_channels=n_in,
            out_channels=1,
            hidden_channels=width,
            n_layers=depth,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Official SpectralConv uses torch.fft -> force fp32 regardless of the
        # outer bf16 autocast context.
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = self.net(x.float())
        return out[:, :, :H_ORIG, :W_ORIG]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
