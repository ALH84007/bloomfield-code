"""
models/ignnk_sat.py
IGNNK (Wu et al., AAAI'21) at the FUSION configs C2 / C3 — official D_GCN architecture.

This is the same faithful IGNNK as models/ignnk.py (vendored official code in
models/ignnk_official/: order-K diffusion graph convolution with forward/backward
random-walk matrices, spatiotemporal window input, self-supervised node masking),
with satellite node features added.  It replaces the earlier C2/C3 stand-in
(models/sagk.py, a from-scratch 3-layer PyG GCNConv net), which was a DIFFERENT
architecture from the C1 IGNNK row and therefore not a within-model C1->C2->C3
comparison.

Architectural diff vs models/ignnk.py (the ONLY change)
------------------------------------------------------
The official net is

    GNN1 = D_GCN(h,  z, k)              # h = window length (per-node feature width)
    GNN2 = D_GCN(z,  z, k)
    GNN3 = D_GCN(z,  h, k, 'linear')

Satellite features enter by widening the FIRST layer only:

    GNN1 = D_GCN(h + n_sat, z, k)       # GNN2 / GNN3 untouched; GNN3 still outputs h

so the input tensor becomes (batch, h + n_sat, n_nodes):

    channels [0 : h]           station log1p-CHL window / E_maxvalue  (identical to C1)
    channels [h : h + n_sat]   satellite features at that node, for the window's
                               LAST timestep (the scene being predicted)

    C2  n_sat = 2 : [goci_norm_px, goci_valid]
    C3  n_sat = 4 : [goci_norm_px, goci_valid, olci_norm_px, olci_valid]

models/ignnk_official/ is NEVER edited: the official IGNNK module is instantiated
unchanged and its ``GNN1`` attribute is then replaced by a wider ``D_GCN``.

Everything else is identical to the C1 path: W=12 window, E_maxvalue normalisation,
self-supervised node masking (mask_ratio), strict leave-target-out (the target column
is zeroed over the WHOLE window — never its own history), Gaussian station->pixel
edges + random-walk matrices in predict_field, Huber(delta=1) loss, internal
validation on the last 15% of training window starts, early stopping / restore-best.

Satellite feature semantics were ported from the archived models/sagk.py (see _archive_sagk/)
-------------------------------------------------------------------
  * scene-level normalisation via dataset.scene._apply_goci_norm / _apply_olci_norm
    (goci_norm rule: (chl - mu_scene) / max(sigma_scene, 0.1) on valid pixels, 0 else);
  * a station node samples its own (grid_row, grid_col) pixel, and gets
    (value, 1.0) only where that sensor's mask channel > 0, else (0, 0);
  * GOCI is indexed by scene time; OLCI is a DAILY field indexed by the Beijing
    date scene[:8];
  * station features are precomputed once over all scene times (avoids per-sample
    full-scene mmap reads during training).

predict_field(): virtual lake-pixel nodes ALSO carry satellite features sampled at
their own pixel from the full scene field.  Without this the satellite could not
influence the reconstructed field at all and C2/C3 would be structurally identical
to C1 (models/ignnk.py zero-fills the pixel columns, which is correct for C1).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG, _apply_goci_norm, _apply_olci_norm, _OLCI_NPY, _OLCI_JSON
from models.ignnk import IGNNK
from models.ignnk_official.basic_structure import D_GCN
from models.ignnk_official.basic_structure import IGNNK as _IGNNKNet
from models.ignnk_official.rw_utils import calculate_random_walk_matrix

# Cache resolution: SCENE_DATA_ROOT selects the lake.
_DATA_ROOT = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data"))
_CACHE_NPY = _DATA_ROOT / "goci_cache.npy"
_CACHE_JSON = _DATA_ROOT / "goci_scenes.json"

_N_SAT = {"C2": 2, "C3": 4}


def _load_goci_cache():
    """GOCI cache: (N, 2, H, W) [log1p_chl, valid]; scene_time -> row."""
    if not (_CACHE_NPY.exists() and _CACHE_JSON.exists()):
        return None, {}
    with open(_CACHE_JSON) as f:
        idx = json.load(f)
    return np.load(_CACHE_NPY, mmap_mode="r"), idx


def _load_olci_cache():
    """OLCI cache: (N, 2, H, W) [raw mg/m3, valid]; date 'YYYYMMDD' (Beijing) -> row."""
    if not (_OLCI_NPY.exists() and _OLCI_JSON.exists()):
        return None, {}
    with open(_OLCI_JSON) as f:
        idx = json.load(f)
    return np.load(_OLCI_NPY, mmap_mode="r"), idx


class IGNNKSat(IGNNK):
    """Official-code IGNNK with satellite node features (C2 = +GOCI, C3 = +GOCI +OLCI)."""

    def __init__(self, config: str = "C2", **kw):
        assert config in _N_SAT, f"IGNNKSat supports C2/C3, got {config!r}"
        # target_history is a C1+T variant knob; the fusion configs stay strict leave-target-out.
        kw.setdefault("target_history", False)
        super().__init__(**kw)
        self.config = config
        self.n_sat = _N_SAT[config]

    # ------------------------------------------------------------------
    # satellite station features (precomputed once over all scene times)
    # ------------------------------------------------------------------
    def _prep_sat(self, dataset: LakeDataset) -> None:
        """Build self._sat_full : (len(self._times_full), n_sat, n_stations) float32,
        row-aligned with self._times_full (the full log_pivot index)."""
        n = len(self.stations)
        tag = f"[IGNNK-{self.config}]"

        pos_df = (dataset._df[["station_name", "grid_row", "grid_col"]]
                  .drop_duplicates("station_name").set_index("station_name"))
        self._s_rows = np.array([int(pos_df.loc[s, "grid_row"]) for s in self.stations])
        self._s_cols = np.array([int(pos_df.loc[s, "grid_col"]) for s in self.stations])
        r, c = self._s_rows, self._s_cols
        inb = (r < H_ORIG) & (c < W_ORIG)

        self._goci_mmap, self._goci_idx = _load_goci_cache()
        if self._goci_mmap is not None:
            print(f"{tag} GOCI mmap cache ({len(self._goci_idx):,} scenes)", flush=True)
        else:
            print(f"{tag} No GOCI cache — GOCI features will be zeros", flush=True)
        self._olci_mmap, self._olci_idx = (_load_olci_cache() if self.config == "C3"
                                           else (None, {}))
        if self.config == "C3":
            if self._olci_mmap is not None:
                print(f"{tag} OLCI mmap cache ({len(self._olci_idx):,} days)", flush=True)
            else:
                print(f"{tag} No OLCI cache — OLCI features will be zeros", flush=True)

        times = [str(t) for t in self._times_full]
        sat = np.zeros((len(times), self.n_sat, n), np.float32)

        if self._goci_mmap is not None:
            print(f"{tag} Precomputing station GOCI features (goci_norm) ...", flush=True)
            for k, sc in enumerate(times):
                j = self._goci_idx.get(sc)
                if j is None:
                    continue
                # cheap pre-check: if no station pixel is valid the full-scene normalisation
                # cannot produce a non-zero station feature, so skip the 2.5 MB read.
                vm = np.asarray(self._goci_mmap[j, 1, r, c], np.float32)
                v = (vm > 0) & inb
                if not v.any():
                    continue
                g = _apply_goci_norm(self._goci_mmap[j].astype(np.float32))
                sat[k, 0][v] = g[0, r, c][v]
                sat[k, 1][v] = 1.0
            print(f"{tag} Done. Valid GOCI station entries: {int((sat[:, 1] > 0).sum()):,}"
                  f" / {sat.shape[0] * n:,} "
                  f"({100.0 * (sat[:, 1] > 0).mean():.2f}%)", flush=True)

        if self.config == "C3" and self._olci_mmap is not None:
            print(f"{tag} Precomputing station OLCI features (olci_norm) ...", flush=True)
            day_key, day_val = None, None      # 1-slot cache: OLCI is one field per day
            for k, sc in enumerate(times):
                day = sc[:8]
                j = self._olci_idx.get(day)
                if j is None:
                    continue
                if day != day_key:
                    vm = np.asarray(self._olci_mmap[j, 1, r, c], np.float32)
                    day_key = day
                    day_val = (_apply_olci_norm(self._olci_mmap[j].astype(np.float32))
                               if ((vm > 0) & inb).any() else None)
                if day_val is None:
                    continue
                v = (day_val[1, r, c] > 0) & inb
                sat[k, 2][v] = day_val[0, r, c][v]
                sat[k, 3][v] = 1.0
            print(f"{tag} Done. Valid OLCI station entries: {int((sat[:, 3] > 0).sum()):,}"
                  f" / {sat.shape[0] * n:,} "
                  f"({100.0 * (sat[:, 3] > 0).mean():.2f}%)", flush=True)

        self._sat_full = sat

    def _sat_at(self, scene) -> np.ndarray:
        """(n_sat, n_stations) satellite station features at `scene` (zeros if unknown)."""
        i = self._tpos_full.get(scene)
        if i is None:
            return np.zeros((self.n_sat, len(self.stations)), np.float32)
        return self._sat_full[i]

    def _pixel_sat(self, scene_time, rows, cols) -> np.ndarray:
        """(n_sat, n_pixels) satellite features sampled at each lake pixel of `scene_time`.
        Same scene-level normalisation as the station features."""
        P = len(rows)
        out = np.zeros((self.n_sat, P), np.float32)
        j = self._goci_idx.get(str(scene_time)) if self._goci_mmap is not None else None
        if j is not None:
            g = _apply_goci_norm(self._goci_mmap[j].astype(np.float32))
            v = g[1, rows, cols] > 0
            out[0][v] = g[0, rows, cols][v]
            out[1][v] = 1.0
        if self.config == "C3" and self._olci_mmap is not None:
            jo = self._olci_idx.get(str(scene_time)[:8])
            if jo is not None:
                o = _apply_olci_norm(self._olci_mmap[jo].astype(np.float32))
                v = o[1, rows, cols] > 0
                out[2][v] = o[0, rows, cols][v]
                out[3][v] = 1.0
        return out

    # ------------------------------------------------------------------
    # fit — models/ignnk.py's fit loop, with the satellite channels appended.
    # Marked "# +SAT" are the only lines that differ from the C1 parent.
    # ------------------------------------------------------------------
    def fit(self, dataset: LakeDataset) -> "IGNNKSat":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = self.device

        self.stations, self._sigma_km, self._A_s, A_q, A_h = self._build_rw(dataset.station_meta)
        self.station_idx = {s: i for i, s in enumerate(self.stations)}
        n = len(self.stations)
        self._s_lons = dataset.station_meta.loc[self.stations, "station_lon"].values.astype(np.float64)
        self._s_lats = dataset.station_meta.loc[self.stations, "station_lat"].values.astype(np.float64)
        self._A_q = torch.from_numpy(A_q).to(dev)
        self._A_h = torch.from_numpy(A_h).to(dev)

        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._gfb = float(dataset.train["chl_mg_m3"].mean())

        log_pivot = dataset.log_pivot()
        self._pivot_full = log_pivot
        self._times_full = list(log_pivot.index)
        self._tpos_full = {t: i for i, t in enumerate(self._times_full)}

        self._prep_sat(dataset)                                            # +SAT

        train_times = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos_full]
        train_rows = sorted(self._tpos_full[t] for t in train_times)
        M = log_pivot.iloc[train_rows][self.stations].values.astype(np.float32)  # (T, n)
        S = self._sat_full[train_rows]                                     # +SAT (T, n_sat, n)
        omask_full = (~np.isnan(M)).astype(np.float32)
        M0 = np.nan_to_num(M, nan=0.0).astype(np.float32)
        self._E = float(M0[omask_full > 0].max()) if omask_full.sum() > 0 else 1.0
        T = M0.shape[0]
        h = self.window
        ns = self.n_sat
        print(f"[IGNNK-{self.config}] train steps={T}  window={h}  nodes={n}  "
              f"n_sat={ns}  E_max={self._E:.3f}", flush=True)
        gv = float((S[:, 1] > 0).mean()) * 100.0
        msg = f"[IGNNK-{self.config}] train-window GOCI valid: {gv:.2f}%"
        if self.config == "C3":
            msg += f"   OLCI valid: {float((S[:, 3] > 0).mean()) * 100.0:.2f}%"
        print(msg, flush=True)

        # official net, GNN1 widened to h + n_sat (models/ignnk_official/ untouched)   # +SAT
        self.net = _IGNNKNet(h, self.hidden, self.order)
        self.net.GNN1 = D_GCN(h + ns, self.hidden, self.order)             # +SAT
        self.net = self.net.to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        crit = torch.nn.HuberLoss(delta=1.0)   # unified value loss (Huber δ=1)

        n_m = max(1, int(round(n * self.mask_ratio)))
        starts = np.arange(0, max(1, T - h))
        n_iv = max(1, int(round(len(starts) * 0.15)))
        tr_starts, iv_starts = starts[:-n_iv], starts[-n_iv:]
        iv_rng = np.random.default_rng(self.seed + 123)
        iv_hide = iv_rng.integers(0, n, size=len(iv_starts))

        def _internal_val_mae():
            self.net.eval()
            errs = []
            with torch.no_grad():
                for s, hd in zip(iv_starts, iv_hide):
                    win = M0[s:s + h][None].copy(); om = omask_full[s:s + h][None]
                    if om[0, -1, hd] == 0:
                        continue
                    truth = win[0, -1, hd]
                    inp = win.copy()
                    if self.target_history:
                        inp[0, -1, hd] = 0.0
                    else:
                        inp[0, :, hd] = 0.0
                    x = (inp / self._E).astype("float32")
                    x = np.concatenate([x, S[s + h - 1][None]], axis=1)     # +SAT (1, h+ns, n)
                    pred = float(self.net(torch.from_numpy(x).to(dev),
                                          self._A_q, self._A_h)[0, -1, hd].cpu()) * self._E
                    errs.append(abs(np.expm1(max(0.0, pred)) - np.expm1(truth)))
            self.net.train()
            return float(np.mean(errs)) if errs else float("inf")

        best_mae, best_state, patience, pc = float("inf"), None, 8, 0
        for ep in range(self.epochs):
            rng.shuffle(tr_starts)
            tot, nb = 0.0, 0
            for bstart in range(0, len(tr_starts), self.batch_size):
                bs = tr_starts[bstart:bstart + self.batch_size]
                win = np.stack([M0[s:s + h] for s in bs], 0)
                om  = np.stack([omask_full[s:s + h] for s in bs], 0)
                sat = S[bs + h - 1]                                        # +SAT (B, ns, n)
                miss = np.ones_like(win)
                for j in range(len(bs)):
                    hide = rng.choice(n, size=n_m, replace=False)
                    if self.target_history:
                        miss[j, -1, hide] = 0.0
                    else:
                        miss[j, :, hide] = 0.0
                inp = (win * om * miss / self._E).astype("float32")
                inp = np.concatenate([inp, sat], axis=1)                   # +SAT (B, h+ns, n)
                out = (win / self._E).astype("float32")
                x_res = self.net(torch.from_numpy(inp).to(dev), self._A_q, self._A_h)
                om_t = torch.from_numpy(om).to(dev)
                loss = crit(x_res * om_t, torch.from_numpy(out).to(dev) * om_t)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss.detach()) * len(bs); nb += len(bs)
            iv_mae = _internal_val_mae()
            if iv_mae < best_mae:
                best_mae = iv_mae; best_state = {k: v.detach().cpu().clone()
                                                 for k, v in self.net.state_dict().items()}; pc = 0
            else:
                pc += 1
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  epoch {ep+1:3d}/{self.epochs}  loss={tot/max(nb,1):.5f}  "
                      f"iv_MAE={iv_mae:.3f}  best={best_mae:.3f}", flush=True)
            if pc >= patience:
                print(f"  early stop @ epoch {ep+1} (best iv_MAE={best_mae:.3f})", flush=True); break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    # ------------------------------------------------------------------
    # inference — the parent's predict() is reused verbatim; it only needs the
    # window builder to hand back the satellite-augmented input.
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _window_ending_at(self, scene, drop_idx):
        base = super()._window_ending_at(scene, drop_idx)     # (h, n) or None, target masked
        if base is None:
            return None
        return np.concatenate([base, self._sat_at(scene)], axis=0).astype("float32")

    @torch.no_grad()
    def predict_field(self, dataset: LakeDataset, scene_time: str,
                      extra_holdout: tuple = ()) -> np.ndarray:
        """Virtual-node field reconstruction (identical graph/random-walk construction to
        models/ignnk.py). The ONLY difference: virtual lake-pixel nodes carry the satellite
        features of their own pixel, so satellite structure can reach the field."""
        dataset.load_lake_meta()
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        n_s = len(self.stations)
        drop = {self.station_idx[s] for s in extra_holdout if s in self.station_idx}
        win = self._window_ending_at(scene_time, drop)        # (h + n_sat, n_s)
        if win is None:
            field = np.full((H_ORIG, W_ORIG), np.nan, np.float32); field[rows, cols] = self._gfb; return field
        dlat = p_lats[:, None] - self._s_lats[None, :]
        dlon = (p_lons[:, None] - self._s_lons[None, :]) * np.cos(np.radians(p_lats[:, None]))
        dist = np.sqrt(dlat ** 2 + dlon ** 2) * 111.0
        w_sp = np.exp(-(dist ** 2) / (self._sigma_km ** 2)).astype(np.float32)  # (P, n_s)
        P = len(rows)
        N = n_s + P
        A = np.zeros((N, N), np.float32)
        A[:n_s, :n_s] = self._A_s
        A[:n_s, n_s:] = w_sp.T
        A[n_s:, :n_s] = w_sp
        A_q = torch.from_numpy(calculate_random_walk_matrix(A).T.astype("float32")).to(self.device)
        A_h = torch.from_numpy(calculate_random_walk_matrix(A.T).T.astype("float32")).to(self.device)
        h, ns = self.window, self.n_sat
        X = np.zeros((1, h + ns, N), np.float32)
        X[0, :, :n_s] = win                                   # station window + station satellite
        X[0, h:, n_s:] = self._pixel_sat(scene_time, rows, cols)   # +SAT pixel satellite features
        out = self.net(torch.from_numpy(X).to(self.device), A_q, A_h)
        pix = out[0, -1, n_s:].cpu().numpy() * self._E
        field = np.full((H_ORIG, W_ORIG), np.nan, np.float32)
        # Clip in log space at 9.0 before expm1, matching evaluation.structure.dump_cnn_fields.
        # Every other field-emitting model in the benchmark is bounded this way; leaving IGNNK-sat
        # unbounded would make its r_grad incomparable with theirs (pixel-level goci_norm z-scores
        # reach |16|, which expm1 turns into ~1e6 on a handful of pixels).
        field[rows, cols] = np.maximum(0.0, np.expm1(np.clip(pix, None, 9.0)))
        return field
