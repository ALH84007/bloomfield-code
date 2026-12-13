"""
dataset/scene.py
Scene-level dataset for deep learning baselines (U-Net C1/C2/C3/C4).

One sample = one (scene_time, held-out station) pair.

Input tensor channels
---------------------
  C1  [station_chl, station_mask, lat, lon, lake_mask, sin_doy, cos_doy, sin_hr, cos_hr]  (9)
       sparse station context only (leave-target-out); no satellite
  C2  [goci_norm, goci_mask, static(3), time(4), station_chl, station_mask]  (11)
       station + GOCI (SINGLE satellite) — the GOCI-only fusion
  C3  C2 + [olci_norm, olci_mask]  (13)   station + GOCI + OLCI (TWO satellites)
  C4  C3 + W prior GOCI frames [norm,mask]*W + W prior NEIGHBOUR-station lags [val,mask]*W  (13 + 4*W)
       C3 + temporal lookback (GOCI is the high-frequency temporal source; no target self-history).
       Scientific readouts: C2-C1 = GOCI value; C3-C2 = OLCI marginal value; C4-C3 = temporal.

GOCI preprocessing: scene-level normalisation (C2, C3, C4)
-----------------------------------------------------------
r(GOCI_pixel, station_CHL) = 0.001 — absolute values carry no information.
GOCI encodes spatial structure only (within-scene median r = 0.164).
Per-scene LOO bias correction works for only 13.6% of scenes → 3-distribution
inconsistency in training data.

Scene normalisation eliminates bias and produces consistent spatial signals:

  valid  = goci_mask > 0
  chl    = expm1(log1p_chl)          # back to linear CHL space
  mu, σ  = chl[valid].mean(), chl[valid].std()
  g_norm = where(valid, (chl − mu) / max(σ, 0.1), 0.0)

Output ch0 = g_norm  (z-scored within scene, 0 where cloud/invalid).
Gradients are preserved: ∇g_norm = ∇chl / σ  (same spatial direction).

Spatial dims
------------
  Lake bbox  : per-lake from meta (Taihu 215x272, Chaohu 99x201, Hongze 189x241)
  U-Net input: H_PAD x W_PAD (each lake rounded up to a multiple of 32)
  Crop back  : first H_ORIG rows x W_ORIG cols of model output

GOCI cache (optional but strongly recommended for training speed)
-----------------------------------------------------------------
  Run  python scripts/00b_cache_goci.py  once to create:
    data/goci_cache.npy    float16  (N_scenes, 2, H_ORIG, W_ORIG)
    data/goci_scenes.json  dict: scene_time → row index

  When present, SceneDataset loads them automatically (mmap, zero-copy).
  Without the cache, each __getitem__ loads a raw NPZ from disk (~0.7 s/item).
"""
from __future__ import annotations

import bisect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Global GPU fast-math autotune (applied once, on first import by any runner).
# Inputs are a FIXED spatial size (H_PAD x W_PAD), so cudnn can benchmark and cache the
# fastest conv algorithm; TF32 matmul/conv is a large speed win on H100 with negligible
# numerical effect. Fairness-neutral: applied uniformly to every model and lake.
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

# Unified C4 look-back window: all C4 models share the same W. CNN channel-stack models
# represent the W-frame history by stacking W prior
# GOCI frames (2ch each) + W prior NEIGHBOUR-station lag frames (2ch each) onto C3.
# Native-sequence models (KITS/CSDI/ImputeFormer/DarkFarseer/IGNNK) use window=W.
W_LOOKBACK = 12

# scenario-agnostic: env vars (SCENE_DATA_ROOT / SCENE_META) select the data/scenario; default = tai
_META_NPZ   = Path(os.environ.get("SCENE_META",
                                  Path(__file__).parents[2] / "data" / "tai" / "goci" / "full" / "lake_meta_taihu.npz"))
_DATA_ROOT  = Path(os.environ.get("SCENE_DATA_ROOT",
                                  Path(__file__).parents[2] / "data" / "tai"))
_CACHE_NPY  = _DATA_ROOT / "goci_cache.npy"
_CACHE_JSON = _DATA_ROOT / "goci_scenes.json"
_OLCI_NPY   = _DATA_ROOT / "olci_cache.npy"     # date-indexed Sentinel-3 OLCI (scripts/cache_olci.py)
_OLCI_JSON  = _DATA_ROOT / "olci_dates.json"    # 'YYYYMMDD' (Beijing) -> row; ch0 raw mg/m3, ch1 valid

# Per-lake grid: derived from the lake_meta (Taihu 215x272, Chaohu 99x201, Hongze 189x241).
# H_PAD/W_PAD round up to a multiple of 32 for the ResNet/U-Net encoders. NEVER hardcode a lake.
if _META_NPZ.exists():
    _m = np.load(_META_NPZ)
    H_ORIG, W_ORIG = (int(x) for x in _m["lake_mask"].shape)
else:
    H_ORIG, W_ORIG = 215, 272
H_PAD = int(np.ceil(H_ORIG / 32.0) * 32)
W_PAD = int(np.ceil(W_ORIG / 32.0) * 32)


# ── helpers ────────────────────────────────────────────────────────────────

def loader_kwargs(batch_size: int, num_workers: int, pin_memory: bool = False) -> dict:
    """Shared DataLoader kwargs. When workers>0, keep them alive across epochs and prefetch
    ahead so the GPU never waits on the CPU dataloader — a fairness-neutral speedup (does not
    touch model/loss/seed/batch). Callers add collate_fn afterwards if needed."""
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        # prefetch_factor=2 (the torch default): 12 workers x 4 would keep ~48 batches in flight
        # (~5GB pinned) and thrash RAM-limited servers; 2 is enough to hide the loader.
        kw.update(persistent_workers=True, prefetch_factor=2)
    return kw


def _load_static_features(meta_npz: Path = _META_NPZ) -> np.ndarray:
    """Return (3, H_PAD, W_PAD) float32: [lat_norm, lon_norm, lake_mask]."""
    d = np.load(meta_npz)
    lat  = d["lat"].astype(np.float32)
    lon  = d["lon"].astype(np.float32)
    mask = d["lake_mask"].astype(np.float32)

    lat_n = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
    lon_n = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)

    def _pad(a: np.ndarray) -> np.ndarray:
        return np.pad(a, ((0, H_PAD - H_ORIG), (0, W_PAD - W_ORIG)), mode="constant")

    return np.stack([_pad(lat_n), _pad(lon_n), _pad(mask)], axis=0)


def _load_goci_channels_npz(npz_path: str | Path) -> np.ndarray:
    """Return (2, H_ORIG, W_ORIG) float32: [log1p_chl, valid_mask]. Fallback."""
    d = np.load(npz_path)
    chl  = d["chl"].astype(np.float32)
    flag = d["flag"].astype(np.int16)
    valid   = (chl > 0) & (flag < 8)
    log_chl = np.where(valid, np.log1p(chl), 0.0)
    return np.stack([log_chl, valid.astype(np.float32)], axis=0)


def _apply_goci_norm(g: np.ndarray) -> np.ndarray:
    """
    Scene-level normalisation of GOCI CHL.

    g : (2, H, W) float32 — [log1p_chl, valid_mask]

    Returns a copy of g with ch0 replaced by (chl − μ) / max(σ, 0.1),
    where μ and σ are the mean and std of valid CHL pixels in this scene.
    Cloud-covered / invalid pixels remain 0.  Gradients are preserved:
    ∇g_norm = ∇chl / σ  (same spatial direction as raw CHL).
    """
    g = g.copy()
    valid = g[1] > 0
    if not valid.any():
        return g
    chl = np.expm1(g[0])
    mu    = float(chl[valid].mean())
    sigma = float(chl[valid].std())
    g[0]  = np.where(valid, (chl - mu) / max(sigma, 0.1), 0.0)
    return g


def _apply_olci_norm(o: np.ndarray) -> np.ndarray:
    """Scene-level normalisation of OLCI CHL. o : (2, H, W) [chl_mg_m3, valid_mask].
    OLCI cache ch0 is RAW mg/m3 (unlike GOCI cache which stores log1p), so we normalise
    it directly: ch0 -> (chl - mu) / max(sigma, 0.1) on valid pixels, 0 elsewhere. Same
    per-scene, direction-preserving normalisation as GOCI so the two satellites are
    represented consistently."""
    o = o.copy()
    valid = o[1] > 0
    if not valid.any():
        return o
    chl = o[0]
    mu    = float(chl[valid].mean())
    sigma = float(chl[valid].std())
    o[0]  = np.where(valid, (chl - mu) / max(sigma, 0.1), 0.0)
    return o


# ── dataset ────────────────────────────────────────────────────────────────

class SceneDataset(Dataset):
    """
    Parameters
    ----------
    split_df  : rows from split_index.csv for one split
    config    : 'C1', 'C2', 'C3', or 'C4'
    goci_norm : if True (default), apply scene-level normalisation to GOCI
                channels: ch0 = (chl − μ) / max(σ, 0.1), 0 where invalid
    meta_npz  : path to lake_meta_taihu.npz (auto-detected)
    """

    # Channel counts per config (redefined 2026-07 for two-satellite fusion):
    #   Two-satellite input contract:
    #   C1 stations only (9); C2 station + GOCI, single satellite (11);
    #   C3 station + GOCI + OLCI, two satellites (13); C4 = C3 + temporal lookback (13 + 4*W).
    #   Readouts: C2-C1 = GOCI value; C3-C2 = OLCI marginal; C4-C3 = temporal.
    N_CH = {"C1": 9, "C2": 11, "C3": 13, "C4": 13 + 4 * W_LOOKBACK}

    def __init__(
        self,
        split_df: pd.DataFrame,
        config: str = "C2",
        goci_norm: bool = True,
        filter_empty_goci: int = 0,
        meta_npz: Path = _META_NPZ,
        full_df: "pd.DataFrame | None" = None,
        return_gate: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        filter_empty_goci : if > 0, drop all samples whose scene has fewer than
            this many valid GOCI pixels. Recommended for C2/C3/C4 training (e.g. 500)
            so the model sees satellite data during training. Set 0 (default) to
            keep all scenes (always use 0 for val/test splits for fair evaluation).
        return_gate : if True, __getitem__ appends (w_goci, w_olci) = per-scene
            reliability gates max(0, r_{k,t}) from outputs/scene_rt.csv, for the
            gated gradient loss. Default False keeps the
            legacy 4-tuple so existing run scripts are untouched.
        """
        assert config in ("C1", "C2", "C3", "C4"), f"unsupported config {config!r}"
        self.config     = config
        self.goci_norm  = goci_norm
        self.return_gate = return_gate
        self._df = split_df.reset_index(drop=True).copy()
        self._filter_empty_goci = filter_empty_goci
        self._df["chl_mg_m3"] = self._df["chl_value"] * 1000.0

        self._df["_scene_dt"] = pd.to_datetime(
            self._df["scene_time_beijing"].astype(str), format="%Y%m%d_%H%M%S"
        )
        self._df["_doy"]  = self._df["_scene_dt"].dt.dayofyear.astype(float)
        self._df["_hour"] = (
            self._df["_scene_dt"].dt.hour + self._df["_scene_dt"].dt.minute / 60.0
        )

        # Static features: (3, H_PAD, W_PAD)
        self._static = _load_static_features(meta_npz)

        # Per-scene station lookup — needed by all configs
        self._scene_stations: dict[str, list[dict]] = {}
        for scene, grp in self._df.groupby("scene_time_beijing"):
            self._scene_stations[scene] = grp[
                ["station_name", "grid_row", "grid_col", "chl_mg_m3"]
            ].to_dict("records")

        # NPZ fallback paths
        self._npz_paths: dict[str, str] = (
            self._df.drop_duplicates("scene_time_beijing")
            .set_index("scene_time_beijing")["scene_npz_path"]
            .to_dict()
        )

        # GOCI mmap cache (preferred) or in-memory cache
        self._goci_mmap: np.ndarray | None = None
        self._goci_idx: dict[str, int] = {}

        if _CACHE_NPY.exists() and _CACHE_JSON.exists():
            self._goci_mmap = np.load(_CACHE_NPY, mmap_mode="r")
            with open(_CACHE_JSON) as f:
                self._goci_idx = json.load(f)
            norm_flag = " + scene-norm" if goci_norm else ""
            print(f"  [{config}] GOCI mmap cache ({len(self._goci_idx):,} scenes){norm_flag}")
        else:
            print(f"  [{config}] No GOCI cache — loading NPZ on-the-fly (slow!)")
            print(f"    → Run: python scripts/00b_cache_goci.py")

        # OLCI mmap cache (date-indexed) — needed by C3/C4 (C2 is GOCI-only single satellite)
        self._olci_mmap: np.ndarray | None = None
        self._olci_idx: dict[str, int] = {}
        if config in ("C3", "C4"):
            if _OLCI_NPY.exists() and _OLCI_JSON.exists():
                self._olci_mmap = np.load(_OLCI_NPY, mmap_mode="r")
                with open(_OLCI_JSON) as f:
                    self._olci_idx = json.load(f)
                print(f"  [{config}] OLCI mmap cache ({len(self._olci_idx):,} days)")
            else:
                print(f"  [{config}] No OLCI cache — OLCI channels will be 0."
                      f"  → Run: python scripts/cache_olci.py")

        # Per-scene per-satellite reliability gates w_{k,t}=max(0, r_{k,t}) for the gated gradient
        # loss (optional refinement; scripts/precompute_rt.py). If the table is ABSENT we must NOT
        # emit zero gates — that silently zeroes the whole gradient loss. Instead we disable gating
        # (return_gate=False) so run_epoch falls back to the UNGATED GOCI gradient loss, i.e. the
        # gradient supervision stays ON (OLCI remains a coverage-only input channel, gate 0).
        self._gate: dict[str, tuple[float, float]] = {}
        if self.return_gate and config != "C1":
            _out = Path(os.environ.get("SCENE_OUT", _DATA_ROOT / "outputs"))
            rt_csv = next((p for p in (_out / "scene_rt.csv", _DATA_ROOT / "scene_rt.csv") if p.exists()), None)
            if rt_csv is not None:
                rt = pd.read_csv(rt_csv)
                for _, rr in rt.iterrows():
                    self._gate[str(rr["scene_time_beijing"])] = (
                        max(0.0, rr["r_goci"]) if pd.notna(rr["r_goci"]) else 0.0,
                        max(0.0, rr["r_olci"]) if pd.notna(rr["r_olci"]) else 0.0,
                    )
                print(f"  [{config}] reliability gates loaded ({len(self._gate):,} scenes)")
            else:
                self.return_gate = False   # no reliability table -> ungated GOCI gradient loss (ON)
                print(f"  [{config}] no scene_rt.csv -> UNGATED GOCI gradient supervision (grad loss ON)")

        # Sorted scene-time list for C4 previous-frame lookup (lexicographic == chronological)
        self._sorted_goci_scenes: list[str] = (
            sorted(self._goci_idx.keys()) if self._goci_mmap is not None else []
        )

        # Drop scenes with no (or too few) valid GOCI pixels for C2/C3/C4 training
        if filter_empty_goci > 0 and config in ("C2", "C3", "C4") and self._goci_mmap is not None:
            valid_scenes = {
                scene for scene, idx in self._goci_idx.items()
                if int(self._goci_mmap[idx, 1].sum()) >= filter_empty_goci
            }
            orig_n = len(self._df)
            self._df = self._df[
                self._df["scene_time_beijing"].isin(valid_scenes)
            ].reset_index(drop=True)
            kept_n = len(self._df)
            print(f"  [{config}] GOCI scene filter (≥{filter_empty_goci} valid px): "
                  f"{kept_n:,}/{orig_n:,} samples kept")

        # C4: station lag-1 lookup (most recent prior observation per station)
        # Uses full_df (all splits) if provided, otherwise split_df.
        # Sorted by scene_time_beijing (YYYYMMDD_HHMMSS ≡ chronological order).
        self._station_lag: dict[str, tuple[list, list]] = {}
        if config == "C4":
            src = full_df if full_df is not None else split_df
            src = src.copy()
            src["chl_mg_m3_"] = src["chl_value"] * 1000.0
            for sname, grp in src.sort_values("scene_time_beijing").groupby("station_name"):
                self._station_lag[sname] = (
                    grp["scene_time_beijing"].tolist(),
                    np.log1p(grp["chl_mg_m3_"].values).tolist(),
                )

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._df)

    def _load_olci_norm(self, scene: str) -> np.ndarray:
        """Current-day OLCI (scene-normalised) as (2, H_ORIG, W_ORIG); 0 if no OLCI that
        day. OLCI is a daily field, so it is indexed by the Beijing date (scene[:8])."""
        day = scene[:8]
        if self._olci_mmap is not None and day in self._olci_idx:
            o = self._olci_mmap[self._olci_idx[day]].astype(np.float32)
            return _apply_olci_norm(o) if self.goci_norm else o
        return np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)

    def __getitem__(self, idx: int):
        row         = self._df.iloc[idx]
        scene       = row["scene_time_beijing"]
        target_name = row["station_name"]
        doy         = float(row["_doy"])
        hour        = float(row["_hour"])
        r_tgt       = int(row["grid_row"])
        c_tgt       = int(row["grid_col"])
        y_log       = np.float32(np.log1p(row["chl_mg_m3"]))
        w           = np.float32(row["align_weight"])

        # Context stations: exclude target (leave-target-out) and any
        # extra-holdout stations for Leave-k-out (default: none -> standard LOO)
        _extra = getattr(self, "_extra_holdout", {}).get(idx, ())
        context = [
            s for s in self._scene_stations.get(scene, [])
            if s["station_name"] != target_name and s["station_name"] not in _extra
        ]

        n_ch = self.N_CH[self.config]
        X = np.zeros((n_ch, H_PAD, W_PAD), dtype=np.float32)

        # ── C1: no GOCI; channels = [station_chl, station_mask, static(3), time(4)]
        if self.config == "C1":
            # Ch 0-1: sparse station context (leave-target-out)
            for s in context:
                sr, sc = int(s["grid_row"]), int(s["grid_col"])
                X[0, sr, sc] = np.float32(np.log1p(s["chl_mg_m3"]))
                X[1, sr, sc] = 1.0
            # Ch 2-4: static
            X[2:5] = self._static
            # Ch 5-8: time
            X[5] = np.sin(2.0 * np.pi * doy / 365.0)
            X[6] = np.cos(2.0 * np.pi * doy / 365.0)
            X[7] = np.sin(2.0 * np.pi * hour / 24.0)
            X[8] = np.cos(2.0 * np.pi * hour / 24.0)

        # ── C2/C3/C4: satellite fusion; current GOCI (scene-normalised) in ch 0-1
        else:
            if self._goci_mmap is not None and scene in self._goci_idx:
                g = self._goci_mmap[self._goci_idx[scene]].astype(np.float32)
            elif scene in self._npz_paths:
                g = _load_goci_channels_npz(self._npz_paths[scene])
            else:
                g = np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)
            if self.goci_norm:
                g = _apply_goci_norm(g)
            X[0:2, :H_ORIG, :W_ORIG] = g

            # station + GOCI base (ALL of C2/C3/C4): static, time, sparse station context
            X[2:5] = self._static
            X[5] = np.sin(2.0 * np.pi * doy / 365.0)
            X[6] = np.cos(2.0 * np.pi * doy / 365.0)
            X[7] = np.sin(2.0 * np.pi * hour / 24.0)
            X[8] = np.cos(2.0 * np.pi * hour / 24.0)
            for s in context:                                    # ch 9-10 sparse station
                sr, sc = int(s["grid_row"]), int(s["grid_col"])
                X[9,  sr, sc] = np.float32(np.log1p(s["chl_mg_m3"]))
                X[10, sr, sc] = 1.0

            # C3 / C4: + OLCI (second satellite) in ch 11-12. C2 is station + GOCI only.
            if self.config in ("C3", "C4"):
                X[11:13, :H_ORIG, :W_ORIG] = self._load_olci_norm(scene)

            # C4: temporal lookback (GOCI high-freq frames + neighbour lags) at base 13
            if self.config == "C4":
                base = 13
                if self._sorted_goci_scenes:                     # W prior GOCI frames
                    pos = bisect.bisect_left(self._sorted_goci_scenes, scene) - 1
                    for wi in range(W_LOOKBACK):
                        j = pos - wi
                        if j < 0:
                            break
                        prev_g = self._goci_mmap[
                            self._goci_idx[self._sorted_goci_scenes[j]]
                        ].astype(np.float32)
                        if self.goci_norm:
                            prev_g = _apply_goci_norm(prev_g)
                        c = base + 2 * wi
                        X[c:c + 2, :H_ORIG, :W_ORIG] = prev_g
                lag_base = base + 2 * W_LOOKBACK                  # W prior neighbour lags
                if self._station_lag:
                    for s in context:
                        sr, sc = int(s["grid_row"]), int(s["grid_col"])
                        times, vals = self._station_lag.get(s["station_name"], ([], []))
                        pos = bisect.bisect_left(times, scene) - 1
                        for wi in range(W_LOOKBACK):
                            j = pos - wi
                            if j < 0:
                                break
                            X[lag_base + 2 * wi,     sr, sc] = vals[j]
                            X[lag_base + 2 * wi + 1, sr, sc] = 1.0

        out = (
            torch.from_numpy(X),
            torch.tensor(y_log,          dtype=torch.float32),
            torch.tensor([r_tgt, c_tgt], dtype=torch.long),
            torch.tensor(w,              dtype=torch.float32),
        )
        if self.return_gate:
            wg, wo = self._gate.get(scene, (0.0, 0.0))
            out = out + (torch.tensor(wg, dtype=torch.float32),
                         torch.tensor(wo, dtype=torch.float32))
        return out
