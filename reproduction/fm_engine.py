"""fm_engine.py -- controlled inference for the SHIPPED FM checkpoints (weights never modified).

Reproduces run_fm.evaluate_fm / flowmatch.euler_integrate exactly, except that
  * the Euler start noise x0 is drawn from a per-(row, seed) torch.Generator, so every condition is
    evaluated on IDENTICAL noise (paired design), and
  * conditioning inputs (station tokens, GOCI channels/tokens) can be perturbed per sample.

Station information enters FM at inference ONLY through the cross-attention tokens: run_fm uses X[:,0:2]
(GOCI) (+X[:,11:13] OLCI for C3) as UNet input; the X station channels 9-10 are unused by FM. The target
station never appears in any input (GOCIDiffDataset builds context = scene stations minus target).
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import run_fm as R
from models.flowmatch import VelocityUNet, FM_N_IN, GOCIDiffDataset
from dataset.scene import H_ORIG, W_ORIG, H_PAD, W_PAD

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FMEngine:
    def __init__(self, config="C2", ckpt="s1"):
        self.config = config
        self.model = VelocityUNet(n_in=FM_N_IN[config], width=32).to(dev)
        self.model.load_state_dict(torch.load(C.ORIG_OUT / "ckpts" / f"fm_{config.lower()}_{ckpt}.pt",
                                              map_location=dev))
        self.model.eval()
        self.lake = np.load(C.DATA_TAI / "goci" / "full" / "lake_meta_taihu.npz")["lake_mask"].astype(bool)

    # ------------------------------------------------------------ data
    def build(self, scenes):
        df = C.split_df()
        te = df[(df.split == "test") & df.scene_time_beijing.isin(scenes)].reset_index(drop=True)
        ds = GOCIDiffDataset(te, config=self.config, filter_empty_goci=0)
        self.ds = ds
        self.samples, meta = [], []
        for i in range(len(ds)):
            X, y, rc, w, g0, ctx = ds[i]
            row = ds._df.iloc[i]
            ctx_st = [s for s in ds._scene_stations[row.scene_time_beijing] if s["station_name"] != row.station_name]
            self.samples.append(dict(X=X, y=y, rc=rc, ctx=ctx, n_st=len(ctx_st), g0=g0))
            meta.append(dict(row=i, scene=str(row.scene_time_beijing), station=row.station_name,
                             chl=float(row.chl_mg_m3), n_ctx=len(ctx_st),
                             ctx_mean_log=float(np.mean([np.log1p(s["chl_mg_m3"]) for s in ctx_st])) if ctx_st else np.nan,
                             ctx_names="|".join(s["station_name"] for s in ctx_st)))
        self.meta = pd.DataFrame(meta)
        # one designated row per scene for dense-structure scoring (first row, like the shipped dump)
        self.meta["dump_row"] = ~self.meta.duplicated("scene")
        return self.meta

    # GOCI token rows/cols (stride-8 lake grid) -- tokens follow the station tokens in ctx
    def goci_tokens_from(self, g2, time_f):
        return torch.from_numpy(self.ds._goci_tokens(g2, time_f))

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def run(self, rows, seed, n_steps=20, perturb=None, return_fields=False, mode="euler", t0=0.0):
        """Return target-pixel log1p predictions (len(rows),) and optionally (n,H,W) fields (log-space raw).

        mode='euler'  : shipped sampler (Euler from x0~N at t=0, n_steps)
        mode='onestep': diagnostic -- x_t=(1-t0)x0 + t0*x1_obs from the OBSERVABLE target x1 (GOCI + context
                        overlay; no target label), single prediction x_t + v(1-t0).
        """
        preds, fields = [], []
        BS = 32
        for b0 in range(0, len(rows), BS):
            rb = rows[b0:b0 + BS]
            Xs, ctxs, rcs, x0s, x1s = [], [], [], [], []
            for r in rb:
                s = dict(self.samples[r])
                if perturb is not None:
                    s = perturb(s, r)
                Xs.append(s["X"]); ctxs.append(s["ctx"]); rcs.append(s["rc"]); x1s.append(s["g0"])
                g = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(r))
                x0s.append(torch.randn((1, H_PAD, W_PAD), generator=g))
            L = max(1, max(c.shape[0] for c in ctxs))
            ctx = torch.zeros(len(ctxs), L, ctxs[0].shape[1])
            for i, c in enumerate(ctxs):
                ctx[i, :c.shape[0]] = c
            X = torch.stack(Xs).to(dev); ctx = ctx.to(dev); rc = torch.stack(rcs).to(dev)
            x = torch.stack(x0s).to(dev)
            gf = R._goci_feat_from_X(X, self.config)
            if mode == "euler":
                dt = 1.0 / n_steps
                for k in range(n_steps):
                    tb = torch.full((len(rb),), k * dt, device=dev)
                    x = x + self.model(torch.cat([x, gf], 1), tb, ctx) * dt
            else:
                x1 = F.pad(torch.stack(x1s).to(dev), (0, W_PAD - W_ORIG, 0, H_PAD - H_ORIG))
                xt = (1 - t0) * x + t0 * x1
                tb = torch.full((len(rb),), float(t0), device=dev)
                x = xt + self.model(torch.cat([xt, gf], 1), tb, ctx) * (1 - t0)
            xo = x[:, 0, :H_ORIG, :W_ORIG]
            preds.append(xo[torch.arange(len(rb), device=dev), rc[:, 0], rc[:, 1]].float().cpu().numpy())
            if return_fields:
                fields.append(xo.float().cpu().numpy().astype(np.float16))
        preds = np.concatenate(preds)
        return (preds, np.concatenate(fields)) if return_fields else preds


# ---------------------------------------------------------------- perturbations (inference-only)
def p_drop_all_stations(s, r):
    s["ctx"] = s["ctx"][s["n_st"]:]
    return s


def p_shuffle_stations(s, r):
    """Cyclic shift of context-station READINGS among context positions (same scene, same values)."""
    n = s["n_st"]
    if n >= 2:
        c = s["ctx"].clone(); v = c[:n, 6].clone()
        c[:n, 6] = torch.roll(v, 1); s["ctx"] = c
    return s


def p_offset_stations(delta):
    def f(s, r):
        c = s["ctx"].clone(); c[:s["n_st"], 6] += delta; s["ctx"] = c
        return s
    return f


def p_drop_one(j):
    def f(s, r):
        n = s["n_st"]
        if j < n:
            keep = [k for k in range(s["ctx"].shape[0]) if k != j]
            s["ctx"] = s["ctx"][keep]; s["n_st"] = n - 1
        return s
    return f


def make_sat_perturb(engine, kind, donor=None):
    """Perturb GOCI consistently in the UNet input channels AND the GOCI tokens (C2: tokens follow stations).
    kind: 'zero' (remove GOCI: value 0, valid 0 -- occurs in 50% of real test rows), 'swap' (GOCI of a
    different fixed scene), 'smooth' (Gaussian sigma=4px normalized convolution of the valid field)."""
    from scipy.ndimage import gaussian_filter
    ds = engine.ds
    cache = {}

    def g_of(r):
        X = engine.samples[r]["X"]
        return X[0:2, :H_ORIG, :W_ORIG].numpy().copy()

    def f(s, r):
        if kind == "zero":
            g2 = np.zeros((2, H_ORIG, W_ORIG), np.float32)
        elif kind == "swap":
            g2 = g_of(donor[r])
        elif kind == "smooth":
            if r not in cache:
                g2 = g_of(r); v = g2[1] > 0
                num = gaussian_filter(np.where(v, g2[0], 0.0), 4); den = gaussian_filter(v.astype(np.float32), 4)
                g2[0] = np.where(v, num / np.maximum(den, 1e-6), 0.0)
                cache[r] = g2
            g2 = cache[r]
        X = s["X"].clone(); X[0:2, :H_ORIG, :W_ORIG] = torch.from_numpy(g2); s["X"] = X
        row = ds._df.iloc[r]
        tf = ds._time_feat(float(row["_doy"]), float(row["_hour"]))
        n = s["n_st"]; ng = len(ds._goci_rows)
        c = s["ctx"].clone(); c[n:n + ng] = engine.goci_tokens_from(g2, tf); s["ctx"] = c
        return s
    return f
