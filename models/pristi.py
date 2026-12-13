"""
models/pristi.py
FAITHFUL PriSTI (Liu et al., "PriSTI: A Conditional Diffusion Framework for
Spatiotemporal Imputation", ICDE'23) using the OFFICIAL PriSTI vendored in
models/pristi_official/ (main_model.py + diff_models.py + layers.py +
generate_adj.py + utils.py, from LMZZML/PriSTI). Conditional diffusion imputation
with a graph-conv guide network (Guide_diff) — unchanged official core.

lake adaptation (station x time imputation, dual-source):
  * target_dim = 9 stations, seq_len = W (unified C4 look-back, default 12).
  * observed_data = log1p(CHL) station matrix over the window (B, L, K).
  * PriSTI's conditional guide `coeffs` (itp_info) is the natural slot for the
    coarse prior field. We use it to realise the two configs:
      - C1: coeffs = per-station linear interpolation of the conditioned obs
            (the official PriSTI guide, torchcde-free numpy version).
      - C3: coeffs = goci_norm sampled at the 9 station pixels over the window
            => NATIVE GOCI conditioning = the C3 dual-source fusion. GOCI gives a
            gap-free coarse prior (exactly the guide's intended role), and it also
            supplies the prior for the fully-masked target column.
  * Strict LOO (C1-C3 fairness): the target station's WHOLE column is removed from
    conditioning (cond_mask[target, :] = 0) -> no self-history; PriSTI imputes it
    purely from other stations (+ GOCI in C3).
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from dataset.lake_dataset import LakeDataset
from dataset.scene import (W_LOOKBACK, _CACHE_NPY, _CACHE_JSON, _apply_goci_norm,
                           _OLCI_NPY, _OLCI_JSON, _apply_olci_norm)
from models.graph import _haversine_km
from models.pristi_official import PriSTI

_BASE_CFG = {
    "train": {"epochs": 60, "lr": 1.0e-3, "batch_size": 16},
    "diffusion": {
        "layers": 4, "channels": 64, "nheads": 8, "diffusion_embedding_dim": 128,
        "beta_start": 0.0001, "beta_end": 0.2, "num_steps": 100, "schedule": "quad",
        "is_adp": True, "proj_t": 16, "is_cross_t": True, "is_cross_s": True,
        "adj_file": "TAIHU",
    },
    "model": {
        "is_unconditional": 0, "timeemb": 128, "featureemb": 16,
        "target_strategy": "random", "use_guide": True, "mask_sensor": [],
    },
}


class _PriSTINet(PriSTI):
    """PriSTI base with a lake process_data (batch dict -> tensors)."""

    def __init__(self, config, device, target_dim, seq_len):
        super().__init__(target_dim, seq_len, config, device)
        self.config = config

    def process_data(self, batch):
        dev = self.device
        observed_data = batch["observed_data"].to(dev).float()
        observed_mask = batch["observed_mask"].to(dev).float()
        observed_tp = batch["timepoints"].to(dev).float()
        gt_mask = batch["gt_mask"].to(dev).float()
        cut_length = batch["cut_length"].to(dev).long()
        for_pattern_mask = batch["hist_mask"].to(dev).float()
        cond_mask = batch["cond_mask"].to(dev).float()
        coeffs = batch["coeffs"].to(dev).float() if self.use_guide else None

        observed_data = observed_data.permute(0, 2, 1)   # [B, K, L]
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        for_pattern_mask = for_pattern_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)
        if self.use_guide:
            coeffs = coeffs.permute(0, 2, 1)
        return (observed_data, observed_mask, observed_tp, gt_mask,
                for_pattern_mask, cut_length, coeffs, cond_mask)


class PriSTIBaseline:
    def __init__(self, config="C3", window=W_LOOKBACK, epochs=60, lr=1e-3,
                 batch_size=16, patience=15, min_delta=1e-3, device="cuda", seed=1):
        assert config in ("C1", "C2", "C3")
        self.cfg_name = config
        self.use_goci = config in ("C2", "C3")     # C2/C3 condition on the GOCI prior
        self.use_olci = config == "C3"             # only C3 backfills GOCI gaps with OLCI (second sat)
        self.window = window
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size
        self.patience, self.min_delta = patience, min_delta   # early-stop on training-loss plateau (uniform w/ diffusion)
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed

    # ---- station adjacency (Gaussian on haversine) ----
    def _build_adj(self, station_meta):
        lon = station_meta["station_lon"].values.astype(float)
        lat = station_meta["station_lat"].values.astype(float)
        n = len(lon)
        dist = np.zeros((n, n))
        for i in range(n):
            dist[i] = _haversine_km(lon[i], lat[i], lon, lat)
        sigma = np.median(dist[dist > 0])
        adj = np.exp(-(dist ** 2) / (sigma ** 2)).astype(np.float32)
        np.fill_diagonal(adj, 0.0)
        return adj

    # ---- GOCI sampled at the 9 station pixels, per scene (scene-normalised) ----
    def _build_goci_at_stations(self, dataset, times):
        import json
        gpos = dataset._df.drop_duplicates("station_name").set_index("station_name")
        rc = [(int(gpos.loc[s, "grid_row"]), int(gpos.loc[s, "grid_col"])) for s in self.stations]
        g = np.load(_CACHE_NPY, mmap_mode="r")
        idx = json.load(open(_CACHE_JSON))
        # OLCI gap-fill (C3 only): where GOCI is missing at a station pixel, use OLCI (coverage
        # value; OLCI only fills GOCI's gaps -> no sensor mixing where GOCI has signal). C2 = GOCI
        # alone, so the C3-C2 delta isolates OLCI's coverage contribution.
        o_ok = self.use_olci and _OLCI_NPY.exists() and _OLCI_JSON.exists()
        if o_ok:
            oc = np.load(_OLCI_NPY, mmap_mode="r"); oidx = json.load(open(_OLCI_JSON))
        mat = np.zeros((len(times), len(self.stations)), np.float32)
        for ti, t in enumerate(times):
            gg = _apply_goci_norm(g[idx[t]].astype(np.float32)) if t in idx else None
            oo = _apply_olci_norm(oc[oidx[t[:8]]].astype(np.float32)) if (o_ok and t[:8] in oidx) else None
            for si, (r, c) in enumerate(rc):
                if gg is not None and gg[1, r, c] > 0:
                    mat[ti, si] = float(np.clip(gg[0, r, c], -3.0, 3.0))
                elif oo is not None and oo[1, r, c] > 0:
                    mat[ti, si] = float(np.clip(oo[0, r, c], -3.0, 3.0))   # OLCI fills GOCI gap
        return mat

    def _coeffs_window(self, cond_vals, cond_mask, goci_win):
        """Coarse prior for the guide over one window. cond_vals/cond_mask: (L,K)."""
        if self.use_goci:
            return goci_win.astype(np.float32)                      # GOCI prior (C3)
        # C1: per-station linear interpolation over time of conditioned obs
        L, K = cond_vals.shape
        out = np.zeros((L, K), np.float32)
        xs = np.arange(L)
        for k in range(K):
            m = cond_mask[:, k] > 0
            if m.sum() >= 1:
                out[:, k] = np.interp(xs, xs[m], cond_vals[m, k])
            else:
                out[:, k] = 0.0   # normalised-space mean (cond_vals are z-scored); NOT log-mean self._mu
        return out

    def fit(self, dataset: LakeDataset):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed); dev = self.device
        self.stations = list(dataset.station_meta.index)
        self.station_idx = {s: i for i, s in enumerate(self.stations)}
        n = len(self.stations)
        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._gfb = float(dataset.train["chl_mg_m3"].mean())

        pivot = dataset.log_pivot()
        self._times = list(pivot.index); self._tpos = {t: i for i, t in enumerate(self._times)}
        self._mat = pivot[self.stations].values.astype(np.float32)    # (T, n) NaN=missing
        obs = self._mat[~np.isnan(self._mat)]
        self._mu, self._sd = float(obs.mean()), float(obs.std() + 1e-6)
        self._goci = self._build_goci_at_stations(dataset, self._times) if self.use_goci else None

        tr_times = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos]
        rows = sorted(self._tpos[t] for t in tr_times); h = self.window
        self._starts = [r for r in rows if r + h <= len(self._times)]

        cfg = {k: dict(v) for k, v in _BASE_CFG.items()}
        cfg["diffusion"]["station_adj"] = self._build_adj(dataset.station_meta)
        cfg["train"].update(epochs=self.epochs, lr=self.lr, batch_size=self.batch_size)
        self.net = _PriSTINet(cfg, dev, target_dim=n, seq_len=h).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        print(f"[PriSTI {self.cfg_name}] windows={len(self._starts)} W={h} nodes={n} "
              f"use_goci={self.use_goci} device={dev}")

        best_loss, best_state, bad = float("inf"), None, 0    # early-stop on training-loss plateau + restore-best
        # crash-resilient checkpoint (see diffrecon): warm-start from a prior run's best on resume.
        _ck = Path(os.environ.get("SCENE_OUT", "outputs")) / "ckpt" / f"pristi_{self.cfg_name.lower()}_s{self.seed}.pt"
        _ck.parent.mkdir(parents=True, exist_ok=True)
        if _ck.exists():
            try:
                _s = torch.load(_ck, map_location=dev)
                self.net.load_state_dict(_s["model"]); best_loss = _s["best"]
                best_state = {k2: v.detach().cpu().clone() for k2, v in self.net.state_dict().items()}
                print(f"[PriSTI] RESUMED from checkpoint (best={best_loss:.4f})")
            except Exception as _e:
                print(f"[PriSTI] checkpoint load failed ({_e}); starting fresh")
        for ep in range(self.epochs):
            rng.shuffle(self._starts); tot = torch.zeros((), device=dev); nb = 0   # GPU-accumulate
            self.net.train()
            for k in range(0, len(self._starts), self.batch_size):
                batch = self._make_batch(self._starts[k:k + self.batch_size], rng, train=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):   # bf16: ~2x on H100
                    loss = self.net(batch, is_train=1)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)   # stability
                opt.step()
                tot += loss.detach(); nb += 1
            avg = (tot / max(nb, 1)).item()
            if np.isfinite(avg) and avg < best_loss * (1 - self.min_delta):   # relative improvement
                best_loss = avg; bad = 0
                best_state = {k2: v.detach().cpu().clone() for k2, v in self.net.state_dict().items()}
                try: torch.save({"model": best_state, "best": best_loss}, _ck)   # persist best -> survives crash
                except Exception: pass
            else:
                bad += 1
            if (ep + 1) % 10 == 0 or ep == 0 or bad >= self.patience:
                print(f"  epoch {ep+1:3d}/{self.epochs} loss={avg:.4f} best={best_loss:.4f} bad={bad}/{self.patience}")
            if bad >= self.patience:                          # plateau-triggered stop (never cuts a still-improving run)
                print(f"[PriSTI] converged (plateau) at epoch {ep+1}"); break
        if best_state is None:                      # all-NaN/inf training -> fail LOUD, never predict with un-trained weights
            raise RuntimeError("[PriSTI] training never produced a finite loss (all NaN/inf) — "
                               "aborting so run.py marks this a FAILURE instead of silently keeping garbage.")
        self.net.load_state_dict(best_state)
        # KEEP checkpoint (do NOT unlink): predict() can OOM under contention; preserving the trained
        # weights lets a predict-OOM'd job warm-start instead of retraining. Result-neutral (cleanup only).
        self.net.eval()
        return self

    def _win_arrays(self, s):
        h = self.window
        w = self._mat[s:s + h]
        mask = (~np.isnan(w)).astype(np.float32)
        val = np.nan_to_num((w - self._mu) / self._sd, nan=0.0)
        # goci_norm is already a scene z-score (clipped [-3,3]); use directly as the
        # diffusion guide prior (do NOT re-normalise by CHL stats).
        goci = self._goci[s:s + h].astype(np.float32) if self.use_goci else None
        return val, mask, goci

    def _make_batch(self, starts, rng, train, cond_drop=None):
        h, n = self.window, len(self.stations); dev = self.device
        B = len(starts)
        od = np.zeros((B, h, n), np.float32); om = np.zeros((B, h, n), np.float32)
        cm = np.zeros((B, h, n), np.float32); co = np.zeros((B, h, n), np.float32)
        for b, s in enumerate(starts):
            val, mask, goci = self._win_arrays(s)
            od[b] = val; om[b] = mask
            if train:
                # random conditioning subset of observed (rest are targets)
                cond = mask.copy()
                obsij = np.argwhere(mask > 0)
                if len(obsij):
                    hide = obsij[rng.choice(len(obsij), max(1, int(0.3 * len(obsij))), replace=False)]
                    cond[hide[:, 0], hide[:, 1]] = 0.0
                cm[b] = cond
            else:
                cond = mask.copy()
                if cond_drop is not None:
                    cond[:, cond_drop[b]] = 0.0        # strict LOO: whole target column
                cm[b] = cond
            co[b] = self._coeffs_window(val, cm[b], goci)
        z = lambda a: torch.from_numpy(a)
        return {
            "observed_data": z(od).to(dev), "observed_mask": z(om).to(dev),
            "gt_mask": z(cm).to(dev), "cond_mask": z(cm).to(dev),
            "hist_mask": z(om).to(dev), "coeffs": z(co).to(dev),
            "timepoints": torch.arange(h, dtype=torch.float32).unsqueeze(0).repeat(B, 1).to(dev),
            "cut_length": torch.zeros(B, dtype=torch.long).to(dev),
        }

    @torch.no_grad()
    def predict(self, dataset, eval_df, n_samples=5):
        h = self.window
        rows = list(eval_df.iterrows()); preds = np.full(len(rows), np.nan)
        todo = []
        for i, (_, r) in enumerate(rows):
            sc, t = r["scene_time_beijing"], r["station_name"]
            ti = self.station_idx.get(t)
            if ti is None or sc not in self._tpos:
                preds[i] = self._fb.get(t, self._gfb); continue
            end = self._tpos[sc]; s = end - h + 1
            if s < 0:
                preds[i] = self._fb.get(t, self._gfb); continue
            todo.append((i, s, ti))
        for k in tqdm(range(0, len(todo), 16), desc="PriSTI predict", ncols=88):
            chunk = todo[k:k + 16]
            batch = self._make_batch([c[1] for c in chunk], None, train=False,
                                     cond_drop=[c[2] for c in chunk])
            samples, _, _, _, _ = self.net.evaluate(batch, n_samples)   # (B,ns,K,L)
            med = samples.median(dim=1).values                          # (B,K,L)
            for bi, (i, s, ti) in enumerate(chunk):
                v = float(med[bi, ti, h - 1].cpu()) * self._sd + self._mu
                preds[i] = max(0.0, float(np.expm1(v)))
        for i, (_, r) in enumerate(rows):
            if np.isnan(preds[i]):
                preds[i] = self._fb.get(r["station_name"], self._gfb)
        return preds
