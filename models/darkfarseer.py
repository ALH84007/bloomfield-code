"""
models/darkfarseer.py
DarkFarseer (Liang et al., arXiv:2501.02808, 2025) adapted to the 9-station
lake kriging benchmark (C1: spatial station graph, no GOCI).

The model code under models/darkfarseer/ is VENDORED UNCHANGED from the
official repo (DKRG-HEU/DarkFarseer): SeTS temporal-style enhancement,
SpatialConvOrderK diffusion GCN, RSCL contrastive loss, SDGS graph denoising.
Only the data pipeline (lake pivot -> windows -> Sample-Mask-Reconstruct
training; column-reconstruction LOO inference) is written here.

FAITHFUL-ADAPTATION NOTES (documented for the paper, §5.4):
  * DarkFarseer REQUIRES a sparse graph (its denoising/contrastive mechanisms
    assume road-/region-topology sparsity). A fully-connected 9-node Gaussian
    graph yields one biconnected component with no articulation points, which
    collapses RSCL/SDGS. We therefore build a sparse k-NN station graph (k=3),
    matching how the method runs on AIR36 (36 nodes, threshold 0.5).
  * DarkFarseer needs regular `time_window`-length sequences. lake satellite
    scenes are irregularly spaced; we build windows from chronologically
    ordered scene times (an approximation; Delta t varies). Documented honestly.
  * The held-out station is masked over the whole window (strict virtual-sensor
    setting), so DarkFarseer here uses neighbours' temporal context but NOT the
    target station's own lag -> closest to a C1 (no-GOCI) station method that
    additionally exploits neighbour temporal windows.

Field output reuses the IGNNK Gaussian virtual-node IDW expansion for
consistency with the other station-graph methods in this benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from dataset.scene import W_LOOKBACK   # unified C4 look-back window (=12)
from models.graph import _haversine_km
from models.darkfarseer_official.model import Darkfarseer
from models.darkfarseer_official.bcc_subgraph import get_BBC


# ----------------------------------------------------------------------------
# small helpers (reimplemented from the official utils, kept identical in math)
# ----------------------------------------------------------------------------
def _random_walk_matrix(adj: np.ndarray) -> np.ndarray:
    a = sp.coo_matrix(adj)
    d = np.array(a.sum(1)).flatten()
    d_inv = np.zeros_like(d, dtype=float)
    nz = d != 0
    d_inv[nz] = 1.0 / d[nz]
    return sp.diags(d_inv).dot(a).tocoo().toarray()


def _one_hop(adj: np.ndarray, missing: list[int]) -> torch.Tensor:
    """khop index vector (1 for 1-hop in-neighbours of any missing node)."""
    n = adj.shape[0]
    khop = torch.zeros(n)
    A = torch.tensor(adj)
    rows = A[:, torch.tensor(missing)].T            # "in" direction (as AIR36)
    nz = rows.nonzero(as_tuple=True)
    khop[nz[1]] = 1
    khop[torch.tensor(missing)] = 0
    return khop


class DarkFarseerBaseline:
    """DarkFarseer station-graph kriging (C1, no GOCI)."""

    def __init__(self, hidden: int = 64, time_window: int = W_LOOKBACK, knn: int = 3,
                 drop_percent: float = 0.1, eta: float = 0.01,
                 epochs: int = 120, lr: float = 5e-4, batch_size: int = 32,
                 clip: float = 5.0, n_mask: int = 2, device: str = "cuda",
                 seed: int = 1):
        self.hidden = hidden
        self.h = time_window
        self.knn = knn
        self.drop_percent = drop_percent
        self.eta = eta
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.clip = clip
        self.n_mask = n_mask
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed
        self._fallback: dict[str, float] = {}

    # ---- graph ----
    def _build_sparse_graph(self, station_meta: pd.DataFrame) -> np.ndarray:
        stations = list(station_meta.index)
        n = len(stations)
        lon = station_meta["station_lon"].values.astype(float)
        lat = station_meta["station_lat"].values.astype(float)
        dist = np.zeros((n, n))
        for i in range(n):
            dist[i] = _haversine_km(lon[i], lat[i], lon, lat)
        sigma = np.median(dist[dist > 0])
        w = np.exp(-(dist ** 2) / (sigma ** 2))
        np.fill_diagonal(w, 0.0)
        # sparsify: keep top-knn neighbours per node (symmetric union)
        A = np.zeros((n, n))
        for i in range(n):
            nn_idx = np.argsort(-w[i])[: self.knn]
            A[i, nn_idx] = w[i, nn_idx]
        A = np.maximum(A, A.T)            # symmetrise -> undirected sparse graph
        self.stations = stations
        self.station_idx = {s: i for i, s in enumerate(stations)}
        self._sigma_km = sigma
        self._s_lons = lon
        self._s_lats = lat
        return A

    def fit(self, dataset: LakeDataset) -> "DarkFarseerBaseline":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        import random
        random.seed(self.seed)

        A_s = self._build_sparse_graph(dataset.station_meta)
        n = A_s.shape[0]
        # binary adjacency for BCC; edge_threshold just below min positive weight
        pos = A_s[A_s > 0]
        thr = float(pos.min()) * 0.5 if pos.size else 0.0
        self._A_s = A_s
        (self._BBC, self._notMap, self._pos_sel, self._neg_sel,
         self._neg_ap) = get_BBC(A_s, dataset="TAIHU", edge_threshhold=thr)

        self._fallback = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._global_fb = float(dataset.train["chl_mg_m3"].mean())

        # [T, N] chronological pivot (log1p), NaN -> 0 (0 == missing)
        log_pivot = dataset.log_pivot()
        train_times = sorted(dataset.train["scene_time_beijing"].unique())
        mat = log_pivot.reindex(index=train_times, columns=self.stations).values.astype(np.float32)
        mat = np.nan_to_num(mat, nan=0.0)
        self._train_mat = mat
        T = mat.shape[0]
        print(f"[DarkFarseer] train matrix {mat.shape}, sparse-graph edges="
              f"{int((A_s > 0).sum())}, BCC notMap={len(self._notMap)}")

        dev = self.device
        net = Darkfarseer(sp_degree=2, time_window=self.h, hidden_size=self.hidden,
                          drop_percent=self.drop_percent, testing=False).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        crit = torch.nn.HuberLoss(delta=1.0, reduction="mean")   # unified value loss (Huber δ=1)
        self.net = net
        print(f"[DarkFarseer] params={sum(p.numel() for p in net.parameters()):,}")

        A_q = torch.from_numpy(_random_walk_matrix(A_s).T.astype("float32")).to(dev)
        A_h = torch.from_numpy(_random_walk_matrix(A_s.T).T.astype("float32")).to(dev)

        steps = max(1, T // (self.h * self.batch_size))
        best_loss, best_state = float("inf"), None   # AAAI: best-epoch restore (divergence guard; matches mmgn/pristi)
        for epoch in range(self.epochs):
            net.train()
            tot = torch.zeros((), device=dev)
            for _ in range(steps):
                t0 = np.random.randint(0, T - self.h, size=self.batch_size)
                batch = np.stack([mat[t: t + self.h, :] for t in t0])  # [B,h,N]
                omask = (batch != 0).astype("float32")
                missing = random.sample(range(n), self.n_mask)
                miss_idx = np.ones_like(batch)
                miss_idx[:, :, missing] = 0
                mpred = np.zeros_like(batch)
                mpred[:, :, missing] = 1

                Mf = torch.from_numpy((batch * omask * miss_idx).astype("float32")).to(dev)
                mask = torch.from_numpy(omask).to(dev)
                mpred_t = torch.from_numpy(mpred).to(dev)
                outputs = torch.from_numpy(batch.astype("float32")).to(dev)

                khop = _one_hop(A_s, missing)
                khop_b = khop.bool()
                local = torch.from_numpy((batch * omask).astype("float32"))[:, :, khop_b].to(dev)

                opt.zero_grad()
                X, sp_loss = net(Mf, local, A_q, A_h, A_s, khop.detach(),
                                 missing, self._notMap, self._pos_sel, self._neg_sel)
                loss = crit(X * mask * mpred_t, outputs * mask * mpred_t) + self.eta * sp_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), self.clip)
                opt.step()
                tot += loss.detach()
            avg = (tot / steps).item()
            if np.isfinite(avg) and avg < best_loss:
                best_loss = avg
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  epoch {epoch+1:3d}/{self.epochs}  loss={avg:.4f}  best={best_loss:.4f}")

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        net.testing = True
        return self

    @torch.no_grad()
    def _reconstruct_columns(self, mat: np.ndarray) -> np.ndarray:
        """For each station i held out, reconstruct its full column over mat.
        Returns recon[T, N] where recon[:, i] is station i's virtual-sensor
        reconstruction. Processed in non-overlapping h-blocks (engine style)."""
        dev = self.device
        n = mat.shape[0 + 1]
        T = mat.shape[0]
        A_s = self._A_s
        A_q = torch.from_numpy(_random_walk_matrix(A_s).T.astype("float32")).to(dev)
        A_h = torch.from_numpy(_random_walk_matrix(A_s.T).T.astype("float32")).to(dev)
        recon = np.zeros((T, n), dtype=np.float32)
        Tb = (T // self.h) * self.h

        for i in range(n):
            miss = [i]
            khop = _one_hop(A_s, miss)
            khop_b = khop.bool()
            col = np.zeros(T, dtype=np.float32)
            for s in range(0, Tb, self.h):
                blk = mat[s: s + self.h, :].copy()
                omask = (blk != 0).astype("float32")
                miss_idx = np.ones_like(blk)
                miss_idx[:, miss] = 0
                Mf = torch.from_numpy((blk * omask * miss_idx)[None].astype("float32")).to(dev)
                local = torch.from_numpy((blk * omask)[None].astype("float32"))[:, :, khop_b].to(dev)
                X, _ = self.net(Mf, local, A_q, A_h, A_s, khop.detach(),
                                miss, self._notMap, self._pos_sel, self._neg_sel)
                col[s: s + self.h] = X[0, :, i].cpu().numpy()
            recon[:, i] = col
        return recon

    @torch.no_grad()
    def predict(self, dataset: LakeDataset, eval_df: pd.DataFrame) -> np.ndarray:
        log_pivot = dataset.log_pivot()
        # union of train+test scenes chronological so windows have history context
        all_times = sorted(set(dataset._df["scene_time_beijing"].unique()))
        mat = log_pivot.reindex(index=all_times, columns=self.stations).values.astype(np.float32)
        mat = np.nan_to_num(mat, nan=0.0)
        recon = self._reconstruct_columns(mat)
        time_pos = {t: k for k, t in enumerate(all_times)}

        preds = np.empty(len(eval_df))
        for r, (_, row) in enumerate(eval_df.iterrows()):
            scene = row["scene_time_beijing"]
            tgt = row["station_name"]
            if scene not in time_pos or tgt not in self.station_idx:
                preds[r] = self._fallback.get(tgt, self._global_fb)
                continue
            v = recon[time_pos[scene], self.station_idx[tgt]]
            preds[r] = max(0.0, float(np.expm1(v))) if v != 0 else \
                self._fallback.get(tgt, self._global_fb)
        return preds

    @torch.no_grad()
    def predict_field(self, dataset: LakeDataset, scene_time: str,
                      extra_holdout: tuple[str, ...] = ()) -> np.ndarray:
        """Field via Gaussian virtual-node IDW from reconstructed station values
        (same expansion as IGNNK, for cross-method consistency)."""
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        # station values at this scene = LOO reconstruction (column) for each station
        log_pivot = dataset.log_pivot()
        all_times = sorted(set(dataset._df["scene_time_beijing"].unique()))
        mat = log_pivot.reindex(index=all_times, columns=self.stations).values.astype(np.float32)
        mat = np.nan_to_num(mat, nan=0.0)
        if not hasattr(self, "_recon_cache"):
            self._recon_cache = self._reconstruct_columns(mat)
            self._time_pos = {t: k for k, t in enumerate(all_times)}
        if scene_time not in self._time_pos:
            field = np.full((H_ORIG, W_ORIG), np.nan)
            field[rows, cols] = self._global_fb
            return field
        k = self._time_pos[scene_time]
        sv = np.expm1(np.clip(self._recon_cache[k], 0, None))
        dlat = p_lats[:, None] - self._s_lats[None, :]
        dlon = (p_lons[:, None] - self._s_lons[None, :]) * np.cos(np.radians(p_lats[:, None]))
        dist = np.sqrt(dlat ** 2 + dlon ** 2) * 111.0
        w = np.exp(-(dist ** 2) / (self._sigma_km ** 2))
        w = w / (w.sum(1, keepdims=True) + 1e-8)
        field = np.full((H_ORIG, W_ORIG), np.nan)
        field[rows, cols] = w @ sv
        return field
