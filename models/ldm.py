"""
models/ldm.py
2-stage Latent Diffusion Model for lake CHL field reconstruction.

NOTE (2026-07): the LDM *model* was dropped from the benchmark, but this module is KEPT and
must NOT be deleted — the flow-matching model (models/flowmatch.py + scripts/run_fm.py) imports
shared diffusion components from here (H_ORIG/W_ORIG/H_PAD/W_PAD grid constants + VAE/UNet blocks).
The scripts/run_ldm.py entry script was removed.

Stage 1 — GOCIVAE: compress GOCI field (1, H_PAD, W_PAD) → latent (4, 28, 36).
Stage 2 — CondDenoiserUNet: DDPM in latent space, conditioned on station observations.

Configs (C2/C3/C4) differ in the conditioning token set:
  C2  : 8 station tokens + ~600 GOCI spatial tokens (single satellite)
  C3  : C2 + ~600 OLCI spatial tokens (two-satellite; C3-C2 delta = OLCI)
  C4  : C3 + ~600 previous-GOCI spatial tokens (temporal)
"""
from __future__ import annotations

import bisect
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from dataset.scene import (
    SceneDataset, _apply_goci_norm,
    H_ORIG, W_ORIG, H_PAD, W_PAD,
)

from dataset.scene import _META_NPZ, _DATA_ROOT   # lake-agnostic (env SCENE_META / SCENE_DATA_ROOT)
_CACHE_NPY  = _DATA_ROOT / "goci_cache.npy"
_CACHE_JSON = _DATA_ROOT / "goci_scenes.json"
_OLCI_NPY   = _DATA_ROOT / "olci_cache.npy"     # second satellite (ch0 RAW mg/m3, ch1 valid)
_OLCI_JSON  = _DATA_ROOT / "olci_dates.json"    # 'YYYYMMDD' (Beijing day) -> row

H_LAT, W_LAT = H_PAD // 8, W_PAD // 8   # 28, 36 (latent spatial dims)
LATENT_CH    = 4
D_TOKEN      = 8    # [lat_n, lon_n, sin_doy, cos_doy, sin_hr, cos_hr, chl_log, chl_valid]


# ── Stage 1 dataset ──────────────────────────────────────────────────────────

class GOCISceneDataset(Dataset):
    """Unique satellite scenes for VAE training. Two-satellite (equal treatment): the
    VAE prior learns to compress BOTH GOCI and OLCI dense structural fields (OLCI's raw
    mg/m3 is mapped to the same log1p-CHL space as GOCI's ch0)."""

    def __init__(self, split_df: pd.DataFrame, min_valid_ratio: float = 0.0) -> None:
        if not (_CACHE_NPY.exists() and _CACHE_JSON.exists()):
            raise RuntimeError("GOCI cache not found. Run: python scripts/00b_cache_goci.py")
        self._goci_mmap = np.load(_CACHE_NPY, mmap_mode="r")
        with open(_CACHE_JSON) as f:
            self._goci_idx = json.load(f)
        self._olci_mmap = np.load(_OLCI_NPY, mmap_mode="r") if _OLCI_NPY.exists() else None
        self._olci_idx  = json.load(open(_OLCI_JSON)) if _OLCI_JSON.exists() else {}

        def _ok(mmap, k):
            if min_valid_ratio <= 0:
                return True
            return int(mmap[k, 1].sum()) / (H_ORIG * W_ORIG) >= min_valid_ratio

        self._items = []              # (source, key): source in {"g","o"}
        seen_days = set()
        for sc in split_df["scene_time_beijing"].unique():
            if sc in self._goci_idx and _ok(self._goci_mmap, self._goci_idx[sc]):
                self._items.append(("g", sc))
            day = str(sc)[:8]         # OLCI is daily; add each unique day once
            if (self._olci_mmap is not None and day in self._olci_idx
                    and day not in seen_days and _ok(self._olci_mmap, self._olci_idx[day])):
                seen_days.add(day)
                self._items.append(("o", day))
        n_g = sum(1 for s, _ in self._items if s == "g")
        n_o = sum(1 for s, _ in self._items if s == "o")
        print(f"  [Sat VAE] {len(self._items):,} fields = {n_g} GOCI + {n_o} OLCI "
              f"(min_valid_ratio={min_valid_ratio:.2f})")

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int):
        src, key = self._items[idx]
        if src == "g":
            g   = self._goci_mmap[self._goci_idx[key]].astype(np.float32)
            chl, msk = g[0], g[1]                                   # ch0 already log1p CHL
        else:
            o   = self._olci_mmap[self._olci_idx[key]].astype(np.float32)
            valid = (o[1] > 0).astype(np.float32)
            chl = np.log1p(np.clip(o[0], 0.0, None)) * valid        # raw mg/m3 -> log1p, 0 where invalid
            msk = valid
        chl  = np.pad(chl, ((0, H_PAD - H_ORIG), (0, W_PAD - W_ORIG)))  # (H_PAD, W_PAD)
        mask = np.pad(msk, ((0, H_PAD - H_ORIG), (0, W_PAD - W_ORIG)))
        return (torch.from_numpy(chl[None].astype(np.float32)),   # (1, H_PAD, W_PAD)
                torch.from_numpy(mask[None].astype(np.float32)))  # (1, H_PAD, W_PAD)


# ── Stage 2 dataset ──────────────────────────────────────────────────────────

class GOCIDiffDataset(SceneDataset):
    """Extends SceneDataset to return conditioning tokens and y₀.

    Additional return values (beyond the standard 4-tuple):
      goci_y0 : (1, H_ORIG, W_ORIG) generation target in log1p CHL space
      ctx_tok : (n_ctx, D_TOKEN) station (+ GOCI spatial) conditioning tokens

    y0_mode:
      "goci" (default) — bias-corrected GOCI with station hybrid overlay
      "idw"            — IDW interpolation from context stations only (no GOCI bias)
    """

    _GOCI_STRIDE = 8   # stride for spatial GOCI token sampling in C3/C4

    def __init__(self, split_df, config: str = "C2", y0_mode: str = "goci", **kwargs) -> None:
        assert config in ("C2", "C3", "C4"), f"GOCIDiffDataset supports C2/C3/C4, got {config!r}"
        assert y0_mode in ("goci", "idw"), f"y0_mode must be 'goci' or 'idw', got {y0_mode!r}"
        self.y0_mode = y0_mode
        super().__init__(split_df, config=config, **kwargs)

        d         = np.load(_META_NPZ)
        lat       = d["lat"].astype(np.float32)
        lon       = d["lon"].astype(np.float32)
        lake_mask = d["lake_mask"].astype(np.float32)
        self._lat_n = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
        self._lon_n = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)

        # Precompute lake pixel indices for IDW (static, O(50K) array)
        lr, lc = np.where(lake_mask > 0)
        self._lake_rows = lr.astype(np.float32)
        self._lake_cols = lc.astype(np.float32)
        self._lake_rows_i = lr.astype(np.int32)
        self._lake_cols_i = lc.astype(np.int32)

        if config in ("C2", "C3", "C4"):   # GOCI spatial-token grid (all satellite configs)
            s      = self._GOCI_STRIDE
            gr, gc = np.meshgrid(np.arange(0, H_ORIG, s), np.arange(0, W_ORIG, s), indexing="ij")
            gr, gc = gr.flatten(), gc.flatten()
            ok     = lake_mask[gr, gc] > 0
            self._goci_rows = gr[ok].astype(np.int32)
            self._goci_cols = gc[ok].astype(np.int32)

    def _time_feat(self, doy: float, hour: float) -> np.ndarray:
        return np.array([
            np.sin(2 * np.pi * doy  / 365),
            np.cos(2 * np.pi * doy  / 365),
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
        ], dtype=np.float32)

    def _goci_tokens(self, g: np.ndarray, time_f: np.ndarray) -> np.ndarray:
        """Build GOCI spatial tokens (n_goci, D_TOKEN) from (2,H,W) GOCI array."""
        toks = []
        for gr, gc in zip(self._goci_rows, self._goci_cols):
            chl_v, valid_v = float(g[0, gr, gc]), float(g[1, gr, gc])
            toks.append([float(self._lat_n[gr, gc]), float(self._lon_n[gr, gc]),
                         *time_f, chl_v, valid_v])
        return np.array(toks, dtype=np.float32)   # (n_goci, 8)

    def _olci_tokens(self, o: np.ndarray, time_f: np.ndarray) -> np.ndarray:
        """Build OLCI spatial tokens from (2,H,W) OLCI array, mirroring _goci_tokens so
        the second satellite contributes conditioning tokens equally (two-satellite C3/C4)."""
        toks = []
        for gr, gc in zip(self._goci_rows, self._goci_cols):
            chl_v, valid_v = float(o[0, gr, gc]), float(o[1, gr, gc])
            toks.append([float(self._lat_n[gr, gc]), float(self._lon_n[gr, gc]),
                         *time_f, chl_v, valid_v])
        return np.array(toks, dtype=np.float32)   # (n_olci, 8)

    def _idw_y0(self, context: list) -> np.ndarray:
        """
        IDW interpolation from context stations to all lake pixels.
        Returns (H_ORIG, W_ORIG) log1p CHL field.  No GOCI dependency → no GOCI bias.
        p=2 IDW with epsilon=0.25 (avoids divide-by-zero at station pixels).
        """
        field = np.zeros((H_ORIG, W_ORIG), dtype=np.float32)
        if not context:
            return field
        s_r = np.array([s["grid_row"] for s in context], dtype=np.float32)
        s_c = np.array([s["grid_col"] for s in context], dtype=np.float32)
        s_v = np.array([np.log1p(s["chl_mg_m3"]) for s in context], dtype=np.float32)
        # (n_lake, n_ctx) squared pixel distance
        dr2 = (self._lake_rows[:, None] - s_r[None, :]) ** 2
        dc2 = (self._lake_cols[:, None] - s_c[None, :]) ** 2
        w   = 1.0 / (dr2 + dc2 + 0.25)          # (n_lake, n_ctx)
        field[self._lake_rows_i, self._lake_cols_i] = (w * s_v).sum(1) / w.sum(1)
        return field

    def __getitem__(self, idx: int):
        X, y, rc, w = super().__getitem__(idx)

        row         = self._df.iloc[idx]
        scene       = row["scene_time_beijing"]
        target_name = row["station_name"]
        doy         = float(row["_doy"])
        hour        = float(row["_hour"])
        time_f      = self._time_feat(doy, hour)

        context = [s for s in self._scene_stations[scene]
                   if s["station_name"] != target_name]

        # ── Load GOCI (needed for C3/C4 conditioning tokens and "goci" y0 mode) ─
        g_cur = np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)
        if self._goci_mmap is not None and scene in self._goci_idx:
            g_cur = self._goci_mmap[self._goci_idx[scene]].astype(np.float32)
            if self.goci_norm:
                g_cur = _apply_goci_norm(g_cur)

        # ── Build generation target y₀ ────────────────────────────────────────
        if self.y0_mode == "idw":
            # IDW from context stations: unbiased, no GOCI dependency.
            # GOCI still conditions the flow via ctx tokens (C3/C4).
            y0_field = self._idw_y0(context)
            goci_y0  = torch.from_numpy(y0_field[None])   # (1, H_ORIG, W_ORIG)
        else:
            # Default: hybrid GOCI y₀ (bias-corrected GOCI + station pixel overlay).
            goci_y0 = torch.from_numpy(g_cur[0:1].copy())
            for s in context:
                sr, sc = int(s["grid_row"]), int(s["grid_col"])
                goci_y0[0, sr, sc] = float(np.log1p(s["chl_mg_m3"]))

        # ── Station context tokens ─────────────────────────────────────────
        ctx_list = []
        for s in context:
            sr, sc = int(s["grid_row"]), int(s["grid_col"])
            ctx_list.append([float(self._lat_n[sr, sc]), float(self._lon_n[sr, sc]),
                             *time_f, float(np.log1p(s["chl_mg_m3"])), 1.0])
        ctx_arr = np.array(ctx_list, dtype=np.float32).reshape(-1, 8)  # (n_ctx, 8)

        # ── GOCI spatial tokens: C2 (single satellite) and C3/C4 ───────────────
        if self.config in ("C2", "C3", "C4"):
            goci_tok = self._goci_tokens(g_cur, time_f)   # (n_goci, 8)
            ctx_arr  = np.vstack([ctx_arr, goci_tok])
        # ── OLCI spatial tokens: only C3/C4 (two satellites, equal treatment) ──
        if self.config in ("C3", "C4"):
            o_cur = (self._load_olci_norm(scene) if self._olci_mmap is not None
                     else np.zeros((2, H_ORIG, W_ORIG), np.float32))
            olci_tok = self._olci_tokens(o_cur, time_f)   # (n_olci, 8)
            ctx_arr  = np.vstack([ctx_arr, olci_tok])

        # ── Previous GOCI tokens (C4) ──────────────────────────────────────
        if self.config == "C4" and self._sorted_goci_scenes:
            pos = bisect.bisect_left(self._sorted_goci_scenes, scene) - 1
            if pos >= 0:
                prev_key = self._sorted_goci_scenes[pos]
                g_prev   = self._goci_mmap[self._goci_idx[prev_key]].astype(np.float32)
                if self.goci_norm:
                    g_prev = _apply_goci_norm(g_prev)
                prev_tok = self._goci_tokens(g_prev, time_f)
                ctx_arr  = np.vstack([ctx_arr, prev_tok])

        return X, y, rc, w, goci_y0, torch.from_numpy(ctx_arr)


# ── Stage 1: VAE ─────────────────────────────────────────────────────────────

class _ConvBn(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch), nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch), nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class GOCIVAE(nn.Module):
    """
    Convolutional VAE for GOCI field compression.

    Encoder: (1, H_PAD, W_PAD) → 3× stride-2 → (LATENT_CH, 28, 36) mu/logvar
    Latent : reparameterize → (LATENT_CH, 28, 36)
    Decoder: from_z → 3× ConvTranspose → (1, H_PAD, W_PAD)
    """
    def __init__(self, latent_ch: int = LATENT_CH, width: int = 32, beta: float = 1e-4) -> None:
        super().__init__()
        self.beta = beta
        w = width

        self.enc1 = _ConvBn(1,   w,   stride=2)
        self.enc2 = _ConvBn(w,   w*2, stride=2)
        self.enc3 = _ConvBn(w*2, w*4, stride=2)

        self.to_mu     = nn.Conv2d(w*4, latent_ch, 1)
        self.to_logvar = nn.Conv2d(w*4, latent_ch, 1)
        self.from_z    = nn.Conv2d(latent_ch, w*4, 1)

        self.dec3 = _ConvBn(w*4, w*2)
        self.up3  = nn.ConvTranspose2d(w*2, w*2, 2, stride=2)
        self.dec2 = _ConvBn(w*2, w)
        self.up2  = nn.ConvTranspose2d(w,   w,   2, stride=2)
        self.dec1 = _ConvBn(w,   w)
        self.up1  = nn.ConvTranspose2d(w,   w,   2, stride=2)
        self.head = nn.Conv2d(w, 1, 1)

    def encode(self, x):
        h = self.enc3(self.enc2(self.enc1(x)))
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z):
        h = self.from_z(z)
        h = self.dec3(h)
        h = self.dec2(self.up3(h))
        h = self.dec1(self.up2(h))
        return self.head(self.up1(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + (torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else 0.0)
        return self.decode(z), mu, logvar

    def kl_loss(self, mu, logvar):
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ── Stage 2: Denoiser ─────────────────────────────────────────────────────────

class _SinusoidalEmb(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        half = d // 2
        self.register_buffer(
            "freqs",
            torch.exp(-math.log(10000) * torch.arange(half).float() / half),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        x = t.float().unsqueeze(1) * self.freqs.unsqueeze(0)   # (B, half)
        return torch.cat([x.sin(), x.cos()], dim=-1)


class _ResFilm(nn.Module):
    """ResBlock with FiLM conditioning from a time embedding vector."""

    def __init__(self, in_ch: int, out_ch: int, d_time: int) -> None:
        super().__init__()
        gn = lambda c: nn.GroupNorm(min(8, c), c)
        self.conv1    = nn.Sequential(gn(in_ch),  nn.SiLU(), nn.Conv2d(in_ch,  out_ch, 3, padding=1))
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(d_time, out_ch * 2))
        self.conv2    = nn.Sequential(gn(out_ch), nn.SiLU(), nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip     = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h   = self.conv1(x)
        sc  = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)   # (B, 2C, 1, 1)
        s, b = sc.chunk(2, dim=1)
        h   = h * (1 + s) + b
        return self.conv2(h) + self.skip(x)


class _CrossAttn(nn.Module):
    """Cross-attention: spatial feature map attends to token sequence."""

    def __init__(self, d_q: int, d_kv: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm  = nn.GroupNorm(min(8, d_q), d_q)
        self.kv_p  = nn.Linear(d_kv, d_q)
        self.attn  = nn.MultiheadAttention(d_q, n_heads, batch_first=True)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q   = self.norm(x).reshape(B, C, H * W).transpose(1, 2)  # (B, H*W, C)
        kv  = self.kv_p(ctx)                                       # (B, n_ctx, C)
        out, _ = self.attn(q, kv, kv)
        return x + out.transpose(1, 2).reshape(B, C, H, W)


class CondDenoiserUNet(nn.Module):
    """
    U-Net noise predictor for DDPM in latent space (LATENT_CH, H_LAT, W_LAT).

    Conditioning:
      Time   : FiLM modulation at every ResBlock.
      Stations: cross-attention at the bottleneck.

    Parameters
    ----------
    latent_ch : input/output channels (= LATENT_CH = 4)
    d_time    : time embedding dimension
    d_ctx     : conditioning token dimension (D_TOKEN = 8)
    width     : base channel width (doubled at each downsample level)
    """

    def __init__(
        self,
        latent_ch: int = LATENT_CH,
        d_time:    int = 128,
        d_ctx:     int = D_TOKEN,
        width:     int = 64,
    ) -> None:
        super().__init__()
        w = width
        self.d_time = d_time

        # Time embedding MLP
        self.time_emb = nn.Sequential(
            _SinusoidalEmb(d_time),
            nn.Linear(d_time, d_time * 4), nn.GELU(),
            nn.Linear(d_time * 4, d_time),
        )

        # Context token projection
        self.ctx_proj = nn.Linear(d_ctx, w * 4)

        # Lift
        self.lift = nn.Conv2d(latent_ch, w, 1)

        # Encoder
        self.e1   = _ResFilm(w,    w,    d_time)   # (w,   28, 36)
        self.down1 = nn.MaxPool2d(2)
        self.e2   = _ResFilm(w,    w*2,  d_time)   # (2w,  14, 18)
        self.down2 = nn.MaxPool2d(2)

        # Bottleneck
        self.bot  = _ResFilm(w*2,  w*4,  d_time)   # (4w,   7,  9)
        self.cattn = _CrossAttn(w*4, w*4, n_heads=4)

        # Decoder (with skip connections)
        self.up2  = nn.ConvTranspose2d(w*4, w*2, 2, stride=2)
        self.d2   = _ResFilm(w*4,  w*2,  d_time)   # (2w,  14, 18) — cat with e2 skip
        self.up1  = nn.ConvTranspose2d(w*2, w,   2, stride=2)
        self.d1   = _ResFilm(w*2,  w,    d_time)   # (w,   28, 36) — cat with e1 skip

        # Output head
        self.head = nn.Sequential(
            nn.GroupNorm(min(8, w), w), nn.SiLU(),
            nn.Conv2d(w, latent_ch, 1),
        )

    def forward(
        self,
        z_noisy:    torch.Tensor,   # (B, LATENT_CH, H_LAT, W_LAT)
        t:          torch.Tensor,   # (B,) integer timestep
        ctx_tokens: torch.Tensor,   # (B, n_ctx, D_TOKEN)
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)                            # (B, d_time)
        ctx   = self.ctx_proj(ctx_tokens)                   # (B, n_ctx, 4w)

        h = self.lift(z_noisy)
        h1 = self.e1(h,                    t_emb)           # (B, w, 28, 36)
        h2 = self.e2(self.down1(h1),       t_emb)           # (B, 2w, 14, 18)
        hb = self.bot(self.down2(h2),      t_emb)           # (B, 4w,  7,  9)
        hb = self.cattn(hb, ctx)                            # cross-attn conditioning

        h = self.d2(torch.cat([self.up2(hb), h2], dim=1), t_emb)  # (B, 2w, 14, 18)
        h = self.d1(torch.cat([self.up1(h),  h1], dim=1), t_emb)  # (B, w,  28, 36)
        return self.head(h)                                 # (B, LATENT_CH, 28, 36)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ── DDPM Scheduler ────────────────────────────────────────────────────────────

class DDPMScheduler:
    """Linear beta schedule with DDIM sampling support."""

    def __init__(
        self,
        n_steps: int   = 1000,
        beta_1:  float = 1e-4,
        beta_T:  float = 2e-2,
        device:  str   = "cpu",
    ) -> None:
        self.n_steps = n_steps
        betas       = torch.linspace(beta_1, beta_T, n_steps, device=device)
        alphas      = 1.0 - betas
        alpha_bar   = torch.cumprod(alphas, dim=0)   # (T,)
        self.register = {}
        for k, v in [("betas", betas), ("alphas", alphas), ("alpha_bar", alpha_bar)]:
            self.register[k] = v

    def _ab(self, t: torch.Tensor) -> torch.Tensor:
        """alpha_bar at integer timesteps t (0-indexed)."""
        return self.register["alpha_bar"].to(t.device)[t]

    def q_sample(
        self,
        z0: torch.Tensor,
        t:  torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Add noise: z_t = sqrt(ᾱ_t)·z0 + sqrt(1−ᾱ_t)·ε."""
        ab  = self._ab(t).view(-1, 1, 1, 1)
        eps = torch.randn_like(z0)
        z_t = ab.sqrt() * z0 + (1 - ab).sqrt() * eps
        return z_t, eps

    def estimate_x0(
        self,
        z_t: torch.Tensor,
        eps: torch.Tensor,
        t:   torch.Tensor,
    ) -> torch.Tensor:
        ab  = self._ab(t).view(-1, 1, 1, 1)
        return (z_t - (1 - ab).sqrt() * eps) / ab.sqrt().clamp(min=1e-8)

    @torch.no_grad()
    def ddim_sample(
        self,
        denoiser: nn.Module,
        ctx_tokens: torch.Tensor,
        z_shape:   tuple,
        n_steps:   int = 20,
        device:    str = "cpu",
        seed:      int | None = None,
    ) -> torch.Tensor:
        """Deterministic DDIM sampling from z_T ~ N(0,I).

        Args:
            seed: if provided, seeds torch RNG before sampling z_T so results
                  are reproducible across calls.
        """
        step_size = self.n_steps // n_steps
        timesteps = list(range(self.n_steps - 1, -1, -step_size))[:n_steps]

        if seed is not None:
            torch.manual_seed(seed)
        z = torch.randn(z_shape, device=device)
        for i, tt in enumerate(timesteps):
            t_batch = torch.full((z_shape[0],), tt, device=device, dtype=torch.long)
            eps_pred = denoiser(z, t_batch, ctx_tokens)
            z0_pred  = self.estimate_x0(z, eps_pred, t_batch)

            # DDIM update
            if i < len(timesteps) - 1:
                t_prev = timesteps[i + 1]
                ab_prev = self._ab(
                    torch.full_like(t_batch, t_prev)
                ).view(-1, 1, 1, 1)
                z = ab_prev.sqrt() * z0_pred + (1 - ab_prev).sqrt() * eps_pred
            else:
                z = z0_pred
        return z
