"""
models/mmgn.py
FAITHFUL MMGN (Luo et al., ICLR'24 — Continuous Field Reconstruction from Sparse
Observations with Implicit Neural Networks) using the OFFICIAL MMGNet vendored in
models/mmgn_official/ (Multiplicative & Modulated Gabor Network + per-frame
latent auto-decoding). A neural-field / INR paradigm baseline.

lake adaptation (per-scene continuous CHL field from sparse stations):
  * Each scene = one "frame" with an auto-decoded latent code.
  * Coordinates = normalised (lat, lon); output = log1p(CHL).
  * Train: shared Gabor INR + per-train-scene latents reconstruct observed 9
    stations (MSE).
  * LOO test: freeze the network, optimise a fresh latent for the test scene on
    its non-target observed stations (auto-decoding), then query the target coord.
"""
from __future__ import annotations

import numpy as np
import torch

from dataset.lake_dataset import LakeDataset
from dataset.scene import (_CACHE_NPY, _CACHE_JSON, _apply_goci_norm,
                           _OLCI_NPY, _OLCI_JSON, _apply_olci_norm)
from models.mmgn_official import MMGNet

from dataset.scene import _META_NPZ as _META   # lake-agnostic (env SCENE_META)


class MMGNBaseline:
    """MMGN INR. config='C1' => coords-only; config='C3' => coords + local goci_norm
    appended to the INR input (in_size 2->3), i.e. the continuous field is
    conditioned on the satellite structure at each query location (dual-source)."""

    def __init__(self, config="C1", hidden=128, latent=128, n_layers=4, input_scale=64,
                 epochs=200, lr=1e-3, batch=64, ttopt_steps=30, ttopt_lr=1e-2,
                 device="cuda", seed=1):
        assert config in ("C1", "C2", "C3")
        self.cfg_name = config
        self.use_goci = config in ("C2", "C3")     # C2/C3 append GOCI at the station pixel
        self.use_olci = config == "C3"             # only C3 adds the second satellite (OLCI)
        self.in_size = 2 + int(self.use_goci) + int(self.use_olci)   # C1=2, C2=3, C3=4
        self.hidden, self.latent, self.n_layers, self.input_scale = hidden, latent, n_layers, input_scale
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.ttopt_steps, self.ttopt_lr = ttopt_steps, ttopt_lr
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed

    def _build_goci_at_stations(self, dataset, times, rc):
        """goci_norm sampled at the 9 station pixels per scene (0 where missing)."""
        import json
        g = np.load(_CACHE_NPY, mmap_mode="r"); idx = json.load(open(_CACHE_JSON))
        mat = np.zeros((len(times), len(rc)), np.float32)
        for ti, t in enumerate(times):
            if t not in idx:
                continue
            gn = _apply_goci_norm(g[idx[t]].astype(np.float32))[0]
            for si, (r, c) in enumerate(rc):
                # clip goci_norm outliers (tiny-sigma scenes give z up to ~26) that
                # otherwise blow up the input_scale=64 Gabor INR. p99~2.5, so [-3,3]
                # keeps all real signal.
                mat[ti, si] = float(np.clip(gn[r, c], -3.0, 3.0))
        return mat

    def _build_olci_at_stations(self, dataset, times, rc):
        """olci_norm sampled at station pixels per scene (0 where missing/invalid)."""
        import json
        if not (_OLCI_NPY.exists() and _OLCI_JSON.exists()):
            return np.zeros((len(times), len(rc)), np.float32)
        o = np.load(_OLCI_NPY, mmap_mode="r"); idx = json.load(open(_OLCI_JSON))
        mat = np.zeros((len(times), len(rc)), np.float32)
        for ti, t in enumerate(times):
            k = idx.get(t[:8])
            if k is None:
                continue
            on = _apply_olci_norm(o[k].astype(np.float32))
            for si, (r, c) in enumerate(rc):
                if on[1, r, c] > 0:
                    mat[ti, si] = float(np.clip(on[0, r, c], -3.0, 3.0))
        return mat

    def fit(self, dataset: LakeDataset):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed); dev = self.device
        self.stations = list(dataset.station_meta.index)
        self.station_idx = {s: i for i, s in enumerate(self.stations)}
        n = len(self.stations)
        meta = np.load(_META); lat = meta["lat"].astype(np.float32); lon = meta["lon"].astype(np.float32)
        latg = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
        long = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)
        gpos = dataset._df.drop_duplicates("station_name").set_index("station_name")[["grid_row", "grid_col"]]
        sr = [int(gpos.loc[s, "grid_row"]) for s in self.stations]; sc = [int(gpos.loc[s, "grid_col"]) for s in self.stations]
        self._rc = list(zip(sr, sc))
        # lat/lon coords in [-1,1] (INR convention)
        self._coords_ll = torch.tensor(
            np.stack([2 * np.array([latg[r, c] for r, c in zip(sr, sc)]) - 1,
                      2 * np.array([long[r, c] for r, c in zip(sr, sc)]) - 1], 1), dtype=torch.float32, device=dev)  # (n,2)
        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict(); self._gfb = float(dataset.train["chl_mg_m3"].mean())

        pivot = dataset.log_pivot(); self._pivot = pivot; self._tpos = {t: i for i, t in enumerate(pivot.index)}
        mat = pivot[self.stations].values.astype(np.float32)
        obs = mat[~np.isnan(mat)]; self._mu, self._sd = float(obs.mean()), float(obs.std() + 1e-6)
        self._mat = mat
        # GOCI at station pixels per scene (C3 conditioning); scene z-scored (goci_norm)
        self._goci = (self._build_goci_at_stations(dataset, list(pivot.index), self._rc)
                      if self.use_goci else None)
        self._olci = (self._build_olci_at_stations(dataset, list(pivot.index), self._rc)
                      if self.use_olci else None)
        tr_times = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos]
        tr_rows = [self._tpos[t] for t in tr_times]
        # keep train scenes with >=2 observed
        self._tr_rows = [r for r in tr_rows if np.isfinite(mat[r]).sum() >= 2]
        n_data = len(self._tr_rows)
        print(f"[MMGN {self.cfg_name}] train frames={n_data} stations={n} in_size={self.in_size} device={dev}")

        self.net = MMGNet(in_size=self.in_size, hidden_size=self.hidden, n_data=n_data, latent_size=self.latent,
                          latent_init="zeros", out_size=1, n_layers=self.n_layers,
                          input_scale=self.input_scale, alpha=1.0, filter="Gabor").to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        # VECTORISED: fixed 9 stations -> feed all, mask loss to observed
        Y = np.stack([(mat[r] - self._mu) / self._sd for r in self._tr_rows]).astype(np.float32)  # (n_data,9)
        Mk = np.stack([np.isfinite(mat[r]) for r in self._tr_rows]).astype(np.float32)            # (n_data,9)
        Yt = torch.from_numpy(np.nan_to_num(Y)).to(dev); Mt = torch.from_numpy(Mk).to(dev)
        G_tr = self._goci[self._tr_rows].astype(np.float32) if self.use_goci else None   # (n_data,n)
        O_tr = self._olci[self._tr_rows].astype(np.float32) if self.use_olci else None
        idx_all = np.arange(n_data)
        best_loss, best_state = float("inf"), None
        for ep in range(self.epochs):
            rng.shuffle(idx_all); tot = torch.zeros((), device=dev); nb = 0
            for k in range(0, n_data, self.batch):
                fb = idx_all[k:k + self.batch]
                x = self._make_x(len(fb), G_tr[fb] if self.use_goci else None,
                                 O_tr[fb] if self.use_olci else None)  # (B,9,in_size)
                pred = self.net(x, fb.tolist())[:, :, 0]                # (B,9)
                m = Mt[fb]
                loss = (torch.nn.functional.huber_loss(pred, Yt[fb], reduction="none", delta=1.0) * m).sum() / m.sum().clamp(min=1)   # unified Huber δ=1
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)   # stability
                opt.step()
                tot += loss.detach(); nb += 1
            avg = (tot / max(nb, 1)).item()
            # keep best-loss state -> never ship a diverged epoch (goci C3 could blow up)
            if np.isfinite(avg) and avg < best_loss:
                best_loss = avg
                best_state = {k2: v.detach().cpu().clone() for k2, v in self.net.state_dict().items()}
            if (ep + 1) % 40 == 0 or ep == 0:
                print(f"  epoch {ep+1:3d}/{self.epochs} loss={avg:.4f} best={best_loss:.4f}")
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        # freeze network for test-time latent auto-decoding
        for p in self.net.parameters():
            p.requires_grad_(False)
        return self

    def _make_x(self, B, goci_vals=None, olci_vals=None):
        """(B, n, in_size) INR inputs: [lat, lon] (+goci_norm if C2/C3) (+olci_norm if C3)."""
        x = self._coords_ll.unsqueeze(0).expand(B, -1, -1)
        if self.use_goci:
            g = torch.as_tensor(goci_vals, dtype=torch.float32, device=self.device)  # (B,n)
            x = torch.cat([x, g.unsqueeze(-1)], dim=-1)
        if self.use_olci:
            o = torch.as_tensor(olci_vals, dtype=torch.float32, device=self.device)  # (B,n)
            x = torch.cat([x, o.unsqueeze(-1)], dim=-1)
        return x

    def _forward_z(self, x, z):
        """MMGNet.forward with an external latent z (bypass self.latents)."""
        zi = self.net.filters[0](x) * self.net.bilinear[0](x * 0., z)
        for i in range(1, len(self.net.filters)):
            zi = self.net.bilinear[i](zi, z) * self.net.filters[i](x)
        return self.net.output_layer(zi)[:, :, 0]                       # (B, n)

    def _batched_autodecode(self, x, ctx_mask, ctx_y):
        """x (B,9,in_size), ctx_mask/ctx_y (B,9). Returns z (B,latent)."""
        dev = self.device
        z = torch.zeros(ctx_mask.shape[0], self.latent, device=dev, requires_grad=True)
        opt = torch.optim.Adam([z], lr=self.ttopt_lr)
        y = torch.from_numpy(ctx_y).to(dev); m = torch.from_numpy(ctx_mask).to(dev)
        for _ in range(self.ttopt_steps):
            pred = self._forward_z(x, z)
            loss = (torch.nn.functional.huber_loss(pred, y, reduction="none", delta=1.0) * m).sum() / m.sum().clamp(min=1)   # unified Huber δ=1
            opt.zero_grad(); loss.backward(); opt.step()
        return z.detach()

    def _dense_sat_at(self, scene, rows, cols, which):
        """goci_norm / olci_norm sampled at ALL lake pixels (rows,cols) for a scene, clipped
        [-3,3], 0 where the satellite is absent — the dense analogue of the station sampler."""
        import json
        P = len(rows); out = np.zeros(P, np.float32)
        if which == "goci":
            if not (_CACHE_NPY.exists() and _CACHE_JSON.exists()):
                return out
            g = np.load(_CACHE_NPY, mmap_mode="r"); idx = json.load(open(_CACHE_JSON))
            if scene not in idx:
                return out
            gn = _apply_goci_norm(g[idx[scene]].astype(np.float32))[0]
            out[:] = np.clip(gn[rows, cols], -3.0, 3.0)
        else:  # olci
            if not (_OLCI_NPY.exists() and _OLCI_JSON.exists()):
                return out
            o = np.load(_OLCI_NPY, mmap_mode="r"); idx = json.load(open(_OLCI_JSON))
            k = idx.get(scene[:8])
            if k is None:
                return out
            on = _apply_olci_norm(o[k].astype(np.float32))
            valid = on[1, rows, cols] > 0
            out[valid] = np.clip(on[0, rows, cols][valid], -3.0, 3.0)
        return out

    def predict_field(self, dataset, scene):
        """Dense CHL field (H,W) for one scene: auto-decode a latent from ALL observed stations
        (no LOO — this is the delivered field, not a held-out probe), then query the INR at every
        lake pixel. C2/C3 append the dense goci_norm(/olci_norm) at each pixel, matching training.
        Returns (H,W) in CHL space (expm1), NaN outside the lake — comparable to the GNN dumps."""
        dev = self.device
        if scene not in self._tpos:
            return None
        meta = np.load(_META); mask = meta["lake_mask"].astype(bool); H, W = mask.shape
        lat = meta["lat"].astype(np.float32); lon = meta["lon"].astype(np.float32)
        latg = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
        long = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)
        rows, cols = np.where(mask)
        # 1) auto-decode latent z from the scene's observed stations
        row = self._mat[self._tpos[scene]]; n = len(self.stations)
        ctx = [(j, row[j]) for j in range(n) if np.isfinite(row[j])]
        if not ctx:
            return None
        cm = np.zeros((1, n), np.float32); cy = np.zeros((1, n), np.float32)
        for j, v in ctx:
            cm[0, j] = 1.0; cy[0, j] = (v - self._mu) / self._sd
        srow = self._tpos[scene]
        gv = self._goci[srow][None] if self.use_goci else None
        ov = self._olci[srow][None] if self.use_olci else None
        z = self._batched_autodecode(self._make_x(1, gv, ov), cm, cy)   # (1,latent)
        # 2) dense query at every lake pixel (coords in [-1,1] + dense sat channels)
        cc = np.stack([2 * latg[rows, cols] - 1, 2 * long[rows, cols] - 1], 1).astype(np.float32)
        xd = torch.from_numpy(cc).to(dev).unsqueeze(0)                  # (1,P,2)
        if self.use_goci:
            g = torch.from_numpy(self._dense_sat_at(scene, rows, cols, "goci")).to(dev)
            xd = torch.cat([xd, g.view(1, -1, 1)], dim=-1)
        if self.use_olci:
            o = torch.from_numpy(self._dense_sat_at(scene, rows, cols, "olci")).to(dev)
            xd = torch.cat([xd, o.view(1, -1, 1)], dim=-1)
        with torch.no_grad():
            out = self._forward_z(xd, z).cpu().numpy()[0]              # (P,)
        vals = np.maximum(0.0, np.expm1(np.clip(out * self._sd + self._mu, None, 9.0)))
        f = np.full((H, W), np.nan, np.float32); f[rows, cols] = vals
        return f

    def predict(self, dataset, eval_df, batch=256):
        n = len(self.stations); has_extra = "extra_holdout" in eval_df.columns
        preds = np.full(len(eval_df), np.nan); todo = []
        for i, (_, r) in enumerate(eval_df.iterrows()):
            sc, t = r["scene_time_beijing"], r["station_name"]
            ti = self.station_idx.get(t)
            if ti is None or sc not in self._tpos:
                preds[i] = self._fb.get(t, self._gfb); continue
            row = self._mat[self._tpos[sc]]
            drop = {ti}
            if has_extra:
                drop |= {self.station_idx[s] for s in r["extra_holdout"] if s in self.station_idx}
            ctx = [(j, row[j]) for j in range(n) if j not in drop and np.isfinite(row[j])]
            if not ctx:
                preds[i] = self._fb.get(t, self._gfb); continue
            todo.append((i, ti, ctx, self._tpos[sc]))
        for k in range(0, len(todo), batch):
            ch = todo[k:k + batch]
            cm = np.zeros((len(ch), n), np.float32); cy = np.zeros((len(ch), n), np.float32)
            gv = np.zeros((len(ch), n), np.float32); ov = np.zeros((len(ch), n), np.float32)
            for b, (_, _, ctx, srow) in enumerate(ch):
                for j, v in ctx:
                    cm[b, j] = 1.0; cy[b, j] = (v - self._mu) / self._sd
                if self.use_goci:
                    gv[b] = self._goci[srow]           # goci_norm at all 9 stations (satellite, not self-history)
                if self.use_olci:
                    ov[b] = self._olci[srow]           # olci_norm likewise (C3 only)
            x = self._make_x(len(ch), gv if self.use_goci else None,
                             ov if self.use_olci else None)
            z = self._batched_autodecode(x, cm, cy)
            with torch.no_grad():
                out = self._forward_z(x, z).cpu().numpy()               # (B,9)
            for b, (i, ti, _, _) in enumerate(ch):
                preds[i] = max(0.0, float(np.expm1(out[b, ti] * self._sd + self._mu)))
        for i in range(len(eval_df)):
            if np.isnan(preds[i]):
                preds[i] = self._gfb
        return preds
