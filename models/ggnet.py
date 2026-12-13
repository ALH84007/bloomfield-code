"""
models/ggnet.py
GgNet (De Felice et al., ICLR 2024) adapted to the lake virtual-sensing task.

The official GGNetModel (Graph-Machine-Learning-Group / gdefe/ggnet-virtual-sensing,
built on Torch Spatiotemporal) is VENDORED UNCHANGED and imported from the cloned
repo. Only the lake data pipeline lives here.

GgNet is C3-NATIVE: it models a MULTIVARIATE signal over a nested graph of
locations (G) x variables (g). For each lake:
  variables (features) = [CHL (target), GOCI_at_station (covariate)]  -> C3
  locations (nodes)    = 9 stations
It imputes the target CHL at masked (virtual) station-times from the covariate
+ the location graph. C1 = CHL only (1 variable, location-graph kriging, no
covariate); C2 N/A (GgNet needs the target variable present somewhere).

FAITHFUL-ADAPTATION NOTES (paper §5.4):
  * GgNet's signature mechanism = the covariate (variable graph). The lake
    covariate GOCI@station has r=0.001 with true CHL and ~4.7% match rate, so the
    variable graph carries little signal -> GgNet should reduce to a location-graph
    method (empirically demonstrating "covariate methods degrade when the covariate
    is uninformative").
  * GgNet is spatiotemporal (temporal conv kernel=3) -> needs a window of >=3
    consecutive timesteps; built from the chronological scene pivot (irregular dt,
    documented).

Output field uses the same virtual-node Gaussian IDW expansion as IGNNK for
cross-method consistency.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# vendored official model (persistent, in-tree)
_GGNET_REPO = Path(__file__).parent / "ggnet_official"
if str(_GGNET_REPO) not in sys.path:
    sys.path.insert(0, str(_GGNET_REPO))
from virtual_sensing.models.ggnet import GGNetModel   # noqa: E402

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from models.graph import _haversine_km

DATA_ROOT = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data"))


class GgNetBaseline:
    """GgNet virtual sensing (C1: CHL-only; C3: CHL + GOCI covariate)."""

    def __init__(self, config: str = "C3", window: int = 6, hidden: int = 64,
                 epochs: int = 80, lr: float = 5e-4, batch_size: int = 16,
                 mask_ratio: float = 0.25, device: str = "cuda", seed: int = 1):
        assert config in ("C1", "C2", "C3"), "GgNet: C1 (CHL), C2 (CHL+GOCI), C3 (CHL+GOCI+OLCI)"
        self.config = config
        # variables: C1 = station only (1); C2 = station + GOCI (2); C3 = + OLCI (3, two-satellite)
        self.n_vars = {"C1": 1, "C2": 2, "C3": 3}[config]
        self.window = window
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.mask_ratio = mask_ratio
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed

    # ---- build [T, n_stations, n_vars] multivariate matrix ----
    def _build_matrix(self, dataset: LakeDataset, times: list[str]):
        stations = self.stations
        log_pivot = dataset.log_pivot()
        chl = log_pivot.reindex(index=times, columns=stations).values.astype(np.float32)
        chl_mask = ~np.isnan(chl)
        chl = np.nan_to_num(chl, nan=0.0)
        if self.n_vars == 1:
            x = chl[:, :, None]                       # [T, n, 1]  C1: station only
            m = chl_mask[:, :, None]
        else:
            goci = self._goci_pivot.reindex(index=times, columns=stations).values.astype(np.float32)
            goci_mask = ~np.isnan(goci)
            goci = np.nan_to_num(np.log1p(np.clip(goci, 0, None)), nan=0.0)
            layers, masks = [chl, goci], [chl_mask, goci_mask]   # C2: station + GOCI
            if self.n_vars >= 3:                                 # C3: + OLCI (second satellite)
                olci = self._olci_pivot.reindex(index=times, columns=stations).values.astype(np.float32)
                olci_mask = ~np.isnan(olci)
                olci = np.nan_to_num(np.log1p(np.clip(olci, 0, None)), nan=0.0)
                layers.append(olci); masks.append(olci_mask)
            x = np.stack(layers, axis=-1)             # [T, n, n_vars]
            m = np.stack(masks, axis=-1)
        return x, m

    def fit(self, dataset: LakeDataset) -> "GgNetBaseline":
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        import random; random.seed(self.seed)

        self.stations = list(dataset.station_meta.index)
        self.station_idx = {s: i for i, s in enumerate(self.stations)}
        n = len(self.stations)
        # station coords for field expansion
        self._s_lons = dataset.station_meta["station_lon"].values.astype(np.float64)
        self._s_lats = dataset.station_meta["station_lat"].values.astype(np.float64)
        d = np.zeros((n, n))
        for i in range(n):
            d[i] = _haversine_km(self._s_lons[i], self._s_lats[i], self._s_lons, self._s_lats)
        self._sigma_km = np.median(d[d > 0])
        self._fallback = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._global_fb = float(dataset.train["chl_mg_m3"].mean())

        # station-covariate pivots: GOCI for C2/C3, OLCI only for C3 (two-satellite)
        if self.n_vars >= 2:
            gf = pd.read_csv(DATA_ROOT / "goci_station_features.csv")
            self._goci_pivot = gf.pivot_table(index="scene_time_beijing",
                                              columns="station_name",
                                              values="goci_chl_pixel", aggfunc="first")
        if self.n_vars >= 3:
            of = pd.read_csv(DATA_ROOT / "olci_station_features.csv")
            self._olci_pivot = of.pivot_table(index="scene_time_beijing",
                                              columns="station_name",
                                              values="olci_chl_pixel", aggfunc="first")

        train_times = sorted(dataset.train["scene_time_beijing"].unique())
        X, M = self._build_matrix(dataset, train_times)
        self._train_X, self._train_M = X, M
        T = X.shape[0]
        print(f"[GgNet {self.config}] train matrix {X.shape} (T,n,vars), window={self.window}")

        dev = self.device
        self.net = GGNetModel(input_size=self.n_vars, hidden_size=self.hidden,
                              n_nodes=n, pinball=True).to(dev)
        # C1 fix: with a single variable (n_vars==1) the variable-graph diagonal mask is [[inf]],
        # so adj_g = adj_g - inf = -inf and softmax(-inf) = NaN -> the field collapses to a constant
        # (CRPS blows up, r_struct=NaN). Disable the self-mask in that degenerate case so GgNet
        # reduces cleanly to location-graph kriging (the intended C1 ablation).
        if self.n_vars == 1:
            self.net.diag_mask_g = torch.zeros(self.n_vars, self.n_vars, device=dev)
        print(f"[GgNet] params={sum(p.numel() for p in self.net.parameters()):,}")
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        W = self.window
        steps = max(1, T // (W * self.batch_size))
        best_loss, best_state = float("inf"), None   # AAAI: best-epoch restore (divergence guard; matches mmgn/pristi)
        for epoch in range(self.epochs):
            self.net.train(); tot = torch.zeros((), device=dev)
            for _ in range(steps):
                t0 = np.random.randint(0, T - W, size=self.batch_size)
                xb = np.stack([X[t:t + W] for t in t0])          # [b,W,n,f]
                mb = np.stack([M[t:t + W] for t in t0]).astype(bool)
                # VIRTUAL-SENSING mask: hide CHL of random WHOLE station-columns
                # across all W steps (no target self-history leakage), reconstruct.
                target_m = np.zeros_like(mb)
                in_mask = mb.copy()
                for bi in range(xb.shape[0]):
                    n_hide = max(1, int(round(n * self.mask_ratio)))
                    hide_st = np.random.choice(n, size=n_hide, replace=False)
                    obs_col = mb[bi, :, hide_st, 0]               # observed CHL there
                    in_mask[bi, :, hide_st, 0] = False            # hide whole column
                    target_m[bi, :, hide_st, 0] = obs_col         # supervise where truly observed
                x_t = torch.tensor(xb, device=dev)
                in_m = torch.tensor(in_mask, device=dev)
                tgt_m = torch.tensor(target_m, device=dev)
                y = x_t.clone()
                opt.zero_grad()
                x_hat, _ = self.net(x_t, mask=in_m)              # list of pinball chunks
                imp = torch.cat(x_hat, dim=-1)                   # [b,W,n,f*3] (f k order)
                out = imp.view(*imp.shape[:3], self.n_vars, 3)
                med = out[..., 0, 1]                              # CHL median quantile
                loss = (torch.nn.functional.huber_loss(med, y[..., 0], reduction="none", delta=1.0)
                        * tgt_m[..., 0]).sum() / (tgt_m[..., 0].sum() + 1e-8)   # unified Huber δ=1
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step(); tot += loss.detach()
            avg = (tot / steps).item()
            if np.isfinite(avg) and avg < best_loss:
                best_loss = avg
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  epoch {epoch+1:3d}/{self.epochs}  loss={avg:.4f}  best={best_loss:.4f}")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, dataset: LakeDataset, eval_df: pd.DataFrame) -> np.ndarray:
        dev = self.device
        all_times = sorted(set(dataset._df["scene_time_beijing"].unique()))
        X, M = self._build_matrix(dataset, all_times)
        tpos = {t: k for k, t in enumerate(all_times)}
        W = self.window
        has_extra = "extra_holdout" in eval_df.columns
        preds = np.empty(len(eval_df))
        for r, (_, row) in enumerate(eval_df.iterrows()):
            scene, tgt = row["scene_time_beijing"], row["station_name"]
            if scene not in tpos or tgt not in self.station_idx:
                preds[r] = self._fallback.get(tgt, self._global_fb); continue
            k = tpos[scene]
            win = slice(k - W + 1, k + 1) if k - W + 1 >= 0 else slice(0, W)
            xb = X[win][None].copy(); mb = M[win][None].copy().astype(bool)
            ti = self.station_idx[tgt]
            last = xb.shape[1] - 1                   # position of target scene in window
            mb[0, :, ti, 0] = False                  # virtual sensing: hide target CHL
            xb[0, :, ti, 0] = 0.0                    # across the WHOLE window (no self-history)
            if has_extra:                            # Leave-k-out: also hide extras
                for s in row["extra_holdout"]:
                    if s in self.station_idx:
                        ei = self.station_idx[s]
                        mb[0, :, ei, 0] = False; xb[0, :, ei, 0] = 0.0
            x_hat, _ = self.net(torch.tensor(xb, device=dev), mask=torch.tensor(mb, device=dev))
            imp = torch.cat(x_hat, dim=-1)
            out = imp.view(*imp.shape[:3], self.n_vars, 3)
            v = float(out[0, last, ti, 0, 1].cpu())  # median CHL
            preds[r] = max(0.0, float(np.expm1(v))) if v != 0 else \
                self._fallback.get(tgt, self._global_fb)
        return preds

    @torch.no_grad()
    def predict_field(self, dataset: LakeDataset, scene_time: str,
                      extra_holdout: tuple = ()) -> np.ndarray:
        """Field via Gaussian virtual-node IDW from all-station virtual-sensing
        predictions (same expansion as IGNNK/DarkFarseer for cross-method consistency)."""
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        # predict each station via virtual sensing at this scene
        stn_df = pd.DataFrame({"scene_time_beijing": scene_time,
                               "station_name": self.stations})
        if extra_holdout:
            stn_df["extra_holdout"] = [tuple(extra_holdout)] * len(self.stations)
        sv = self.predict(dataset, stn_df)           # (n_stations,) mg/m3
        dlat = p_lats[:, None] - self._s_lats[None, :]
        dlon = (p_lons[:, None] - self._s_lons[None, :]) * np.cos(np.radians(p_lats[:, None]))
        dist = np.sqrt(dlat ** 2 + dlon ** 2) * 111.0
        w = np.exp(-(dist ** 2) / (self._sigma_km ** 2))
        w = w / (w.sum(1, keepdims=True) + 1e-8)
        field = np.full((H_ORIG, W_ORIG), np.nan)
        field[rows, cols] = w @ sv
        return field
