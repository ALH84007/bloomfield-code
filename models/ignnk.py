"""
models/ignnk.py
FAITHFUL IGNNK (Wu et al., AAAI'21) using the official model code vendored in
models/ignnk_official/ (D_GCN diffusion graph convolution + IGNNK class,
copied UNCHANGED from github.com/Kaimaoge/IGNNK).

This replaces the earlier from-scratch models/ignnk.py, which had simplified
the paper's order-K diffusion convolution to a vanilla PyG GCNConv and used a
single-timestep [value, mask] node feature. Here we reproduce the official
protocol:

  * D_GCN diffusion conv with forward/backward random-walk matrices
    A_q = rw(A_s).T , A_h = rw(A_s.T).T  (built via the vendored
    calculate_random_walk_matrix).
  * Spatiotemporal window input X of shape (batch, h, n_nodes); values divided
    by E_maxvalue (max train value) exactly as the official code.
  * Self-supervised training: randomly mask n_m nodes per sample (their whole
    column across the window -> 0), reconstruct the full window, MSE loss over
    observed (non-missing) entries: criterion(X_res*omask, outputs*omask).

lake adaptation (9 stations, irregular scene times):
  * "Time series" = rows of dataset.log_pivot() (scene-times x stations), NaN
    treated as missing (omask=0, excluded from loss), exactly like the official
    treatment of irregular zeros in METR-LA.
  * LOO eval: the target station column is masked over the WHOLE window (strict
    virtual sensing -> no target self-history), so this stays a C1-style spatial
    method. IGNNK-T (models/ignnkt.py) keeps the target-lag variant (C1+T).
  * predict_field(): lake pixels are added as virtual query nodes with Gaussian
    station->pixel edges, one D_GCN forward pass over the augmented graph.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from models.graph import _build_graph, _haversine_km  # reuse Gaussian graph builder
from models.ignnk_official.basic_structure import IGNNK as _IGNNKNet   # alias: `class IGNNK` below shadows it
from models.ignnk_official.rw_utils import calculate_random_walk_matrix


class IGNNK:
    """Official-code IGNNK adapted to the 9-station the lake graph."""

    def __init__(
        self,
        window: int = 12,         # h: temporal window length (unified protocol W=12)
        hidden: int = 64,         # z: hidden dimension
        order: int = 2,           # k: diffusion steps
        mask_ratio: float = 0.3,  # fraction of nodes masked per sample (n_m/n)
        epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 32,
        device: str = "cpu",
        seed: int = 1,
        target_history: bool = False,  # True = IGNNK-T (keep hidden node's own history,
                                       # mask only current step); False = IGNNK (mask whole col)
    ):
        self.target_history = target_history
        self.window = window
        self.hidden = hidden
        self.order = order
        self.mask_ratio = mask_ratio
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.seed = seed

    # ------------------------------------------------------------------
    def _build_rw(self, station_meta):
        """Gaussian station adjacency -> forward/backward random-walk matrices."""
        stations, _, _, sigma = _build_graph(station_meta)
        n = len(stations)
        lon = station_meta["station_lon"].values.astype(float)
        lat = station_meta["station_lat"].values.astype(float)
        d = np.zeros((n, n))
        for i in range(n):
            d[i] = _haversine_km(lon[i], lat[i], lon, lat)
        A_s = np.exp(-(d ** 2) / (sigma ** 2))
        np.fill_diagonal(A_s, 0.0)
        A_q = calculate_random_walk_matrix(A_s).T.astype("float32")
        A_h = calculate_random_walk_matrix(A_s.T).T.astype("float32")
        return stations, sigma, A_s, A_q, A_h

    def fit(self, dataset: LakeDataset) -> "IGNNK":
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

        # Training "time series": rows = train scene-times, cols = stations (log1p)
        log_pivot = dataset.log_pivot()
        self._pivot_full = log_pivot                      # kept for inference windows
        self._times_full = list(log_pivot.index)
        self._tpos_full = {t: i for i, t in enumerate(self._times_full)}

        train_times = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos_full]
        train_rows = sorted(self._tpos_full[t] for t in train_times)
        M = log_pivot.iloc[train_rows][self.stations].values.astype(np.float32)  # (T, n)
        omask_full = (~np.isnan(M)).astype(np.float32)
        M0 = np.nan_to_num(M, nan=0.0).astype(np.float32)
        self._E = float(M0[omask_full > 0].max()) if omask_full.sum() > 0 else 1.0
        T = M0.shape[0]
        h = self.window
        print(f"[IGNNK-faithful] train steps={T}  window={h}  nodes={n}  E_max={self._E:.3f}")

        self.net = _IGNNKNet(h, self.hidden, self.order).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        crit = nn.HuberLoss(delta=1.0)   # unified value loss (Huber δ=1, matches unet/fno reference)

        n_m = max(1, int(round(n * self.mask_ratio)))
        starts = np.arange(0, max(1, T - h))
        # Internal validation: last 15% of the (temporally ordered) training window
        # starts -> distribution-matched, no official-val mismatch, no test peeking.
        n_iv = max(1, int(round(len(starts) * 0.15)))
        tr_starts, iv_starts = starts[:-n_iv], starts[-n_iv:]
        iv_rng = np.random.default_rng(self.seed + 123)
        # Fixed internal-val masking: mask one node per window (rotate through nodes).
        iv_hide = iv_rng.integers(0, n, size=len(iv_starts))

        def _internal_val_mae():
            self.net.eval()
            errs = []
            with torch.no_grad():
                for s, hd in zip(iv_starts, iv_hide):
                    win = M0[s:s + h][None].copy(); om = omask_full[s:s + h][None]
                    if om[0, -1, hd] == 0:      # target not observed at current step -> skip
                        continue
                    truth = win[0, -1, hd]
                    inp = win.copy()
                    if self.target_history:
                        inp[0, -1, hd] = 0.0                  # mask only current step (keep history)
                    else:
                        inp[0, :, hd] = 0.0                   # mask target whole column
                    x = torch.from_numpy((inp / self._E).astype("float32")).to(dev)
                    pred = float(self.net(x, self._A_q, self._A_h)[0, -1, hd].cpu()) * self._E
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
                miss = np.ones_like(win)
                for j in range(len(bs)):
                    hide = rng.choice(n, size=n_m, replace=False)
                    if self.target_history:
                        miss[j, -1, hide] = 0.0           # IGNNK-T: mask only current step (keep own history)
                    else:
                        miss[j, :, hide] = 0.0            # IGNNK: mask whole column
                inp = (win * om * miss / self._E).astype("float32")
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
                print(f"  epoch {ep+1:3d}/{self.epochs}  loss={tot/max(nb,1):.5f}  iv_MAE={iv_mae:.3f}  best={best_mae:.3f}")
            if pc >= patience:
                print(f"  early stop @ epoch {ep+1} (best iv_MAE={best_mae:.3f})"); break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def _window_ending_at(self, scene, drop_idx):
        """Build (1, h, n) input window whose last row is `scene`; target column
        (drop_idx) fully masked. Returns None if scene unknown."""
        if scene not in self._tpos_full:
            return None
        end = self._tpos_full[scene]
        h = self.window
        rows = list(range(max(0, end - h + 1), end + 1))
        n = len(self.stations)
        win = np.zeros((h, n), np.float32)
        mat = self._pivot_full[self.stations].values.astype(np.float32)
        for k, r in enumerate(rows[::-1]):        # fill from the end backwards
            v = mat[r]
            row = np.nan_to_num(v, nan=0.0)
            win[h - 1 - k] = row
        if self.target_history:
            win[h - 1, list(drop_idx)] = 0.0      # IGNNK-T: mask only current step (keep own lag)
        else:
            win[:, list(drop_idx)] = 0.0          # IGNNK: mask target(+extra) whole column
        return (win / self._E).astype("float32")

    @torch.no_grad()
    def predict(self, dataset: LakeDataset, eval_df: pd.DataFrame) -> np.ndarray:
        dev = self.device
        has_extra = "extra_holdout" in eval_df.columns
        preds = np.empty(len(eval_df))
        for i, (_, row) in enumerate(eval_df.iterrows()):
            scene, target = row["scene_time_beijing"], row["station_name"]
            ti = self.station_idx.get(target)
            if ti is None:
                preds[i] = self._fb.get(target, self._gfb); continue
            drop = {ti}
            if has_extra:
                drop |= {self.station_idx[s] for s in row["extra_holdout"] if s in self.station_idx}
            win = self._window_ending_at(scene, drop)
            if win is None or win.sum() == 0:
                preds[i] = self._fb.get(target, self._gfb); continue
            inp = torch.from_numpy(win[None]).to(dev)          # (1, h, n)
            out = self.net(inp, self._A_q, self._A_h)          # (1, h, n)
            log_pred = float(out[0, -1, ti].cpu()) * self._E   # last timestep, un-normalize
            preds[i] = max(0.0, np.expm1(log_pred))
        return preds

    @torch.no_grad()
    def predict_field(self, dataset: LakeDataset, scene_time: str,
                      extra_holdout: tuple = ()) -> np.ndarray:
        """Virtual-node field reconstruction: add lake pixels as query nodes with
        Gaussian station->pixel edges, one D_GCN pass. Uses last-timestep output."""
        dataset.load_lake_meta()
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        n_s = len(self.stations)
        drop = {self.station_idx[s] for s in extra_holdout if s in self.station_idx}
        win = self._window_ending_at(scene_time, drop)
        if win is None:
            field = np.full((H_ORIG, W_ORIG), np.nan, np.float32); field[rows, cols] = self._gfb; return field
        # augmented adjacency (stations + pixels), Gaussian station<->pixel weights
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
        h = self.window
        X = np.zeros((1, h, N), np.float32)
        X[0, :, :n_s] = win                          # station window (pixels = 0)
        out = self.net(torch.from_numpy(X).to(self.device), A_q, A_h)
        pix = out[0, -1, n_s:].cpu().numpy() * self._E
        field = np.full((H_ORIG, W_ORIG), np.nan, np.float32)
        field[rows, cols] = np.maximum(0.0, np.expm1(pix))
        return field
