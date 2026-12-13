"""
models/vnnet.py
VN-Net for CHL field RECONSTRUCTION, borrowing the OFFICIAL fusion module
(LGVNFM: Local-Global Visual-Numerical Fusion) from BUPT-PRIS-727/VN-Net,
adapted from the official seq2seq forecasting pipeline to our single-scene
reconstruction task.

The official VN-Net is a spatiotemporal *forecasting* seq2seq model (station
sequences + meteo image sequences -> forecast), which does not match single-scene
kriging. But its signature contribution — the LGVNFM fusion (station graph node
features cross-attend to the full satellite image feature map, plus a local
image sample at each station) — transfers directly to reconstruction. We reuse:
  * a station-graph branch (GCN over the 9-station Gaussian graph),
  * a GOCI image branch (CNN feature map),
  * the OFFICIAL LGVNFM fusion (node query -> full image key/value attention),
  * a head + IGNNK-style virtual-node injection for the full field.

LGVNFM is vendored verbatim from models/fusion/lgvnfm.py except the region lat/lon
lookup (d60/d96/d139) is replaced by direct grid-position sampling (our stations
carry grid_row/grid_col on the 215x272 grid).
"""
from __future__ import annotations
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from models.graph import _build_graph

_N_NODE_FEAT = 8   # [log_chl, mask, lat_n, lon_n, sin_doy, cos_doy, sin_hr, cos_hr]


class _VBranch(nn.Module):
    """CNN feature extractor over the GOCI field -> (B, d_v, H, W)."""
    def __init__(self, n_in=2, d_v=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(n_in, d_v, 3, padding=1), nn.ReLU(),
            nn.Conv2d(d_v, d_v, 3, padding=1), nn.ReLU(),
            nn.Conv2d(d_v, d_v, 1),
        )

    def forward(self, goci):
        return self.net(goci)


class LGVNFM(nn.Module):
    """Official VN-Net Local-Global Visual-Numerical Fusion, grid-sampling variant.
    Node query (+ local image sample at node grid pos) cross-attends to the full
    image feature map. Vendored formulation from models/fusion/lgvnfm.py."""
    def __init__(self, d_node, d_v, num_heads=4):
        super().__init__()
        self.local_proj = nn.Sequential(nn.Linear(d_v + d_node, d_node), nn.ReLU())
        self.attn = nn.MultiheadAttention(d_node, num_heads, batch_first=True)

    def forward(self, node_feat, img_feat, rows, cols):
        """
        node_feat: (B, N, d_node)      graph node features
        img_feat : (B, d_v, H, W)      GOCI image feature map
        rows,cols: (N,) long           node grid positions on the feature map
        returns  : (B, N, d_node)
        """
        B, N, dnode = node_feat.shape
        # local image sample at each node position (official: image_feature[:,:,hs,ws])
        local = img_feat[:, :, rows, cols].permute(0, 2, 1)                 # (B, N, d_v)
        local_feats = torch.cat([node_feat, local], dim=-1)                # (B, N, d_v+d_node)
        local_feats = self.local_proj(local_feats) + node_feat            # (B, N, d_node)
        # cross-attention: node query -> full image feature map key/value
        img_seq = img_feat.flatten(2).permute(0, 2, 1)                     # (B, H*W, d_v==d_node?)
        out, _ = self.attn(query=local_feats, key=img_seq, value=img_seq)
        return out + local_feats


class VNNet(nn.Module):
    def __init__(self, d_node=32, num_heads=4, n_sat_ch=4):
        super().__init__()
        self.gcn1 = GCNConv(_N_NODE_FEAT, d_node)
        self.gcn2 = GCNConv(d_node, d_node)
        self.drop = nn.Dropout(0.1)
        self.vbranch = _VBranch(n_in=n_sat_ch, d_v=d_node)  # C2: GOCI(2); C3: GOCI(2)+OLCI(2); d_v==d_node
        self.fusion = LGVNFM(d_node, d_node, num_heads)
        self.head = nn.Sequential(nn.Linear(d_node, d_node // 2), nn.ReLU(), nn.Linear(d_node // 2, 1))

    def forward(self, x, edge_index, edge_weight, goci, rows, cols):
        h = F.relu(self.gcn1(x, edge_index, edge_weight))
        h = self.drop(h)
        h = F.relu(self.gcn2(h, edge_index, edge_weight))         # (N, d_node)
        img = self.vbranch(goci)                                  # (1, d_node, H, W)
        fused = self.fusion(h.unsqueeze(0), img, rows, cols)      # (1, N, d_node)
        return self.head(fused.squeeze(0)).squeeze(-1)            # (N,)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ── wrapper (fit / predict) ──────────────────────────────────────────────────
import json
from pathlib import Path
from dataset.scene import (_apply_goci_norm, _OLCI_NPY, _OLCI_JSON, _apply_olci_norm)

_DATA = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data"))
from dataset.scene import _META_NPZ as _META   # lake-agnostic (env SCENE_META)
_DS = 4   # GOCI spatial downsample for the image branch


class VNNetBaseline:
    """VN-Net (official LGVNFM fusion) — station graph + satellite image fusion.
    C2 = GOCI only (2ch image); C3 = GOCI + OLCI (4ch image, two-satellite)."""
    def __init__(self, config="C3", d_node=32, epochs=80, lr=1e-3, batch_size=16, device="cpu", seed=1):
        assert config in ("C2", "C3")
        self.config = config
        self.use_olci = config == "C3"                 # C3 adds OLCI as the second satellite
        self.n_sat_ch = 4 if self.use_olci else 2      # image branch channels: [GOCI(2)] (+[OLCI(2)] in C3)
        self.d_node, self.epochs, self.lr = d_node, epochs, lr
        self.batch_size = batch_size
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.seed = seed

    def _goci_ds(self, scene):
        """Downsampled satellite image (n_sat_ch, h, w) for a scene: [goci_norm, goci_valid]
        (C2), plus [olci_norm, olci_valid] (C3). Zeros where a satellite is absent. Memoized."""
        c = getattr(self, "_gcache_mem", None)
        if c is None:
            c = self._gcache_mem = {}
        if scene in c:
            return c[scene]
        sat = np.zeros((self.n_sat_ch, H_ORIG, W_ORIG), np.float32)
        if self._cache is not None and scene in self._sidx:
            g = _apply_goci_norm(self._cache[self._sidx[scene]].astype(np.float32))
            sat[0] = np.clip(g[0], -3.0, 3.0)
            sat[1] = (g[1] > 0).astype(np.float32)
        if self.use_olci and self._ocache is not None and scene[:8] in self._oidx:
            o = _apply_olci_norm(self._ocache[self._oidx[scene[:8]]].astype(np.float32))
            sat[2] = np.clip(o[0], -3.0, 3.0)
            sat[3] = (o[1] > 0).astype(np.float32)
        out = F.avg_pool2d(torch.from_numpy(sat[None]), _DS)[0].numpy()   # (n_sat_ch, h, w)
        c[scene] = out
        return out

    def fit(self, dataset: LakeDataset):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed); dev = self.device
        stations, ei, ew, _ = _build_graph(dataset.station_meta)
        self.stations = stations; self.station_idx = {s: i for i, s in enumerate(stations)}
        n = len(stations)
        self._ei = ei.to(dev); self._ew = ew.to(dev)
        meta = np.load(_META); lat = meta["lat"].astype(np.float32); lon = meta["lon"].astype(np.float32)
        latn = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
        lonn = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)
        # station grid pos from split_index (grid_row/col)
        gpos = dataset._df.drop_duplicates("station_name").set_index("station_name")[["grid_row", "grid_col"]]
        self._srow = np.array([int(gpos.loc[s, "grid_row"]) for s in stations])
        self._scol = np.array([int(gpos.loc[s, "grid_col"]) for s in stations])
        self._latn = np.array([latn[r, c] for r, c in zip(self._srow, self._scol)], np.float32)
        self._lonn = np.array([lonn[r, c] for r, c in zip(self._srow, self._scol)], np.float32)
        hh, ww = H_ORIG // _DS, W_ORIG // _DS
        self._frow = torch.tensor(np.clip(self._srow // _DS, 0, hh - 1), dtype=torch.long, device=dev)
        self._fcol = torch.tensor(np.clip(self._scol // _DS, 0, ww - 1), dtype=torch.long, device=dev)

        self._cache, self._sidx = None, {}
        if (_DATA / "goci_cache.npy").exists():
            self._cache = np.load(_DATA / "goci_cache.npy", mmap_mode="r")
            self._sidx = json.load(open(_DATA / "goci_scenes.json"))
        self._ocache, self._oidx = None, {}          # OLCI for GOCI gap-fill (coverage)
        if _OLCI_NPY.exists() and _OLCI_JSON.exists():
            self._ocache = np.load(_OLCI_NPY, mmap_mode="r")
            self._oidx = json.load(open(_OLCI_JSON))
        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._gfb = float(dataset.train["chl_mg_m3"].mean())

        pivot = dataset.log_pivot(); self._pivot = pivot; self._tpos = {t: i for i, t in enumerate(pivot.index)}
        dt = pd.to_datetime(pd.Series(list(pivot.index)).astype(str), format="%Y%m%d_%H%M%S")
        self._doy = dict(zip(pivot.index, dt.dt.dayofyear.values))
        self._hr = dict(zip(pivot.index, (dt.dt.hour + dt.dt.minute / 60).values))
        tr_times = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos]
        tr_times = sorted(tr_times)
        n_iv = max(1, int(0.15 * len(tr_times)))
        self._tr_scenes, self._iv_scenes = tr_times[:-n_iv], tr_times[-n_iv:]

        self.net = VNNet(self.d_node, n_sat_ch=self.n_sat_ch).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        mat = pivot[stations].values.astype(np.float32)

        def _feat(scene, drop):
            i = self._tpos[scene]; v = mat[i]
            x = np.zeros((n, _N_NODE_FEAT), np.float32)
            for j in range(n):
                if j not in drop and not np.isnan(v[j]):
                    x[j, 0] = v[j]; x[j, 1] = 1.0
            x[:, 2] = self._latn; x[:, 3] = self._lonn
            x[:, 4] = np.sin(2 * np.pi * self._doy[scene] / 365); x[:, 5] = np.cos(2 * np.pi * self._doy[scene] / 365)
            x[:, 6] = np.sin(2 * np.pi * self._hr[scene] / 24); x[:, 7] = np.cos(2 * np.pi * self._hr[scene] / 24)
            return x

        def _forward(scene, drop):
            x = torch.from_numpy(_feat(scene, drop)).to(dev)
            g = torch.from_numpy(self._goci_ds(scene)[None]).to(dev)
            return self.net(x, self._ei, self._ew, g, self._frow, self._fcol)

        def _iv_mae():
            self.net.eval(); errs = []
            with torch.no_grad():
                for sc in self._iv_scenes:
                    v = mat[self._tpos[sc]]; obs = np.where(~np.isnan(v))[0]
                    if len(obs) < 2: continue
                    tgt = int(rng.choice(obs)); truth = v[tgt]
                    pred = float(_forward(sc, {tgt})[tgt].cpu())
                    errs.append(abs(np.expm1(max(0.0, pred)) - np.expm1(truth)))
            self.net.train(); return float(np.mean(errs)) if errs else float("inf")

        best, best_state, pc, patience = float("inf"), None, 0, 8
        for ep in range(self.epochs):
            rng.shuffle(self._tr_scenes); tot = torch.zeros((), device=dev); nb = 0
            opt.zero_grad()
            for bi, sc in enumerate(self._tr_scenes):
                v = mat[self._tpos[sc]]; obs = np.where(~np.isnan(v))[0]
                if len(obs) < 2: continue
                tgt = int(rng.choice(obs))
                pred = _forward(sc, {tgt})[tgt]
                loss = F.smooth_l1_loss(pred, torch.tensor(float(v[tgt]), device=dev))
                loss.backward()
                if (bi + 1) % self.batch_size == 0:
                    opt.step(); opt.zero_grad()
                tot += loss.detach(); nb += 1
            opt.step(); opt.zero_grad()
            ivm = _iv_mae()
            if ivm < best: best, best_state, pc = ivm, {k: v_.detach().cpu().clone() for k, v_ in self.net.state_dict().items()}, 0
            else: pc += 1
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  epoch {ep+1:3d}/{self.epochs} loss={(tot/max(nb,1)).item():.4f} iv_MAE={ivm:.3f} best={best:.3f}")
            if pc >= patience: print(f"  early stop @ {ep+1}"); break
        if best_state: self.net.load_state_dict(best_state)
        self.net.eval(); self._mat = mat
        return self

    @torch.no_grad()
    def predict_field(self, dataset, scene):
        """Dense CHL field (H,W) via IGNNK-style virtual-node injection (the docstring's promised
        readout): add every lake pixel as a query node with Gaussian station->pixel edges, run the
        GCN + LGVNFM(image cross-attention) once, read the pixel outputs. LGVNFM already supports
        arbitrary node queries, so no architecture change — only a new graph. Cross-attention is
        chunked over nodes to bound memory. CHL space (expm1), NaN outside lake."""
        dev = self.device
        if not hasattr(self, "_mat") or scene not in self._tpos:
            return None
        dataset.load_lake_meta()
        rows, cols, p_lats, p_lons = dataset.lake_pixels
        meta = np.load(_META); H, W = meta["lake_mask"].shape
        lat = meta["lat"].astype(np.float32); lon = meta["lon"].astype(np.float32)
        latn = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
        lonn = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)
        n_s = len(self.stations); P = len(rows); N = n_s + P
        # Gaussian station<->pixel edges (km), sparsified
        s_lat = np.array([lat[r, c] for r, c in zip(self._srow, self._scol)], np.float32)
        s_lon = np.array([lon[r, c] for r, c in zip(self._srow, self._scol)], np.float32)
        dlat = p_lats[:, None] - s_lat[None, :]
        dlon = (p_lons[:, None] - s_lon[None, :]) * np.cos(np.radians(p_lats[:, None]))
        dist = np.sqrt(dlat ** 2 + dlon ** 2) * 111.0
        w_sp = np.exp(-(dist ** 2) / (15.0 ** 2)).astype(np.float32)     # (P, n_s), sigma=15km
        pi, si = np.where(w_sp > 1e-3)
        ei_ss = self._ei.cpu().numpy(); ew_ss = self._ew.cpu().numpy()
        st, px = si.astype(np.int64), (n_s + pi).astype(np.int64)
        ei_sp = np.stack([np.concatenate([st, px]), np.concatenate([px, st])])
        ew_sp = np.concatenate([w_sp[pi, si], w_sp[pi, si]])
        ei = torch.from_numpy(np.concatenate([ei_ss, ei_sp], 1).astype(np.int64)).to(dev)
        ew = torch.from_numpy(np.concatenate([ew_ss, ew_sp]).astype(np.float32)).to(dev)
        # augmented node features
        x = np.zeros((N, _N_NODE_FEAT), np.float32)
        v = self._mat[self._tpos[scene]]
        for j in range(n_s):
            if not np.isnan(v[j]):
                x[j, 0] = v[j]; x[j, 1] = 1.0
        x[:n_s, 2] = self._latn; x[:n_s, 3] = self._lonn
        x[n_s:, 2] = latn[rows, cols]; x[n_s:, 3] = lonn[rows, cols]
        x[:, 4] = np.sin(2 * np.pi * self._doy[scene] / 365); x[:, 5] = np.cos(2 * np.pi * self._doy[scene] / 365)
        x[:, 6] = np.sin(2 * np.pi * self._hr[scene] / 24); x[:, 7] = np.cos(2 * np.pi * self._hr[scene] / 24)
        # feature-map positions for the local image sample (stations + pixels)
        hh, ww = H_ORIG // _DS, W_ORIG // _DS
        frow = torch.tensor(np.concatenate([self._srow, rows]) // _DS, dtype=torch.long, device=dev).clamp(max=hh - 1)
        fcol = torch.tensor(np.concatenate([self._scol, cols]) // _DS, dtype=torch.long, device=dev).clamp(max=ww - 1)
        g = torch.from_numpy(self._goci_ds(scene)[None]).to(dev)
        # GCN over the augmented graph, then chunked LGVNFM + head
        h = F.relu(self.net.gcn1(torch.from_numpy(x).to(dev), ei, ew))
        h = F.relu(self.net.gcn2(h, ei, ew))                             # (N, d_node)
        img = self.net.vbranch(g)                                       # (1, d_node, hh, ww)
        outs = []
        CH = 2048
        for s0 in range(0, N, CH):
            fused = self.net.fusion(h[s0:s0 + CH].unsqueeze(0), img, frow[s0:s0 + CH], fcol[s0:s0 + CH])
            outs.append(self.net.head(fused.squeeze(0)).squeeze(-1))
        pix = torch.cat(outs)[n_s:].cpu().numpy()
        field = np.full((H, W), np.nan, np.float32)
        field[rows, cols] = np.maximum(0.0, np.expm1(np.clip(pix, None, 9.0)))
        return field

    @torch.no_grad()
    def predict(self, dataset, eval_df):
        dev = self.device; n = len(self.stations)
        has_extra = "extra_holdout" in eval_df.columns
        preds = np.empty(len(eval_df))
        for i, (_, row) in enumerate(eval_df.iterrows()):
            scene, target = row["scene_time_beijing"], row["station_name"]
            ti = self.station_idx.get(target)
            if ti is None or scene not in self._tpos:
                preds[i] = self._fb.get(target, self._gfb); continue
            drop = {ti}
            if has_extra:
                drop |= {self.station_idx[s] for s in row["extra_holdout"] if s in self.station_idx}
            v = self._mat[self._tpos[scene]]
            x = np.zeros((n, _N_NODE_FEAT), np.float32)
            for j in range(n):
                if j not in drop and not np.isnan(v[j]):
                    x[j, 0] = v[j]; x[j, 1] = 1.0
            x[:, 2] = self._latn; x[:, 3] = self._lonn
            x[:, 4] = np.sin(2 * np.pi * self._doy[scene] / 365); x[:, 5] = np.cos(2 * np.pi * self._doy[scene] / 365)
            x[:, 6] = np.sin(2 * np.pi * self._hr[scene] / 24); x[:, 7] = np.cos(2 * np.pi * self._hr[scene] / 24)
            g = torch.from_numpy(self._goci_ds(scene)[None]).to(dev)
            out = self.net(torch.from_numpy(x).to(dev), self._ei, self._ew, g, self._frow, self._fcol)
            preds[i] = max(0.0, float(np.expm1(float(out[ti].cpu()))))
        return preds
