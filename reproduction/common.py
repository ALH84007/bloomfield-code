"""common.py -- shared helpers for the generative-failure analysis (read-only w.r.t. benchmark code).

Lake Tai only, original (correctly aligned) data: lake_benchmark_transfer/data/tai.
Imports the UNMODIFIED benchmark modules (models/flowmatch.py, scripts/run_fm.py, dataset/scene.py).
Nothing under lake_benchmark_transfer/ is written; all outputs go to generative_failure_analysis/.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from _paths import CODE, INPUTS, RUNS

REPO = CODE
BENCH = CODE
DATA_TAI = INPUTS / "data/submitted/tai"
ORIG_OUT = INPUTS / "predictions/submitted/tai"                 # read-only: shipped ckpts / preds / fields
GFA = RUNS / "generative"
RES = GFA / "results"

os.environ.setdefault("SCENE_DATA_ROOT", str(DATA_TAI))
os.environ.setdefault("SCENE_META", str(DATA_TAI / "goci" / "full" / "lake_meta_taihu.npz"))
# SCENE_OUT is only read by runners for writing; point it at our dir so nothing lands in outputs/tai
os.environ["SCENE_OUT"] = str(GFA / "scene_out")
(GFA / "scene_out").mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(BENCH / "scripts"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

THETA = 12.0
SCENE_MAX = "20250101"


def split_df() -> pd.DataFrame:
    df = pd.read_csv(DATA_TAI / "split_index.csv")
    df["chl_mg_m3"] = df["chl_value"] * 1000.0
    return df


def train_clim():
    """Per-station TRAINING-window climatology (mg/m3) -- the eval_protocol_v2 axis-1/2 reference."""
    tr = split_df()
    tr = tr[tr.split == "train"].dropna(subset=["chl_mg_m3"])
    return tr.groupby("station_name")["chl_mg_m3"].mean().to_dict(), float(tr["chl_mg_m3"].mean())


def fixed_scene_list(n=80, seed=20261028, min_goci_px=100, min_rows=4):
    """Fixed test-scene subset for Phases C/D: scenes with >=min_goci_px valid GOCI pixels and
    >=min_rows stations (so every LOO target has >=3 context stations). Deterministic."""
    import json
    df = split_df()
    te = df[df.split == "test"]
    g = np.load(DATA_TAI / "goci_cache.npy", mmap_mode="r")
    gi = json.load(open(DATA_TAI / "goci_scenes.json"))
    cnt = te.groupby("scene_time_beijing").size()
    ok = []
    for s, c in cnt.items():
        if c < min_rows or s not in gi:
            continue
        if int(g[gi[s], 1].sum()) >= min_goci_px:
            ok.append(s)
    ok = sorted(ok)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(ok, size=min(n, len(ok)), replace=False).tolist())
    return pick, len(ok)


# ---------------------------------------------------------------- station metrics (log1p space)
def station_metrics(y_obs, y_pred, rmse_ref=None):
    """Point metrics. Value = 1 - RMSE_log/RMSE_clim_log when rmse_ref (clim RMSE on the same rows) is given."""
    from scipy.stats import pearsonr, spearmanr
    y_obs = np.asarray(y_obs, float); y_pred = np.clip(np.asarray(y_pred, float), 0, 229.0)
    lo, lp = np.log1p(y_obs), np.log1p(y_pred)
    e = lp - lo
    out = dict(
        n=len(lo),
        MAE_mg=float(np.mean(np.abs(y_pred - y_obs))),
        RMSE_mg=float(np.sqrt(np.mean((y_pred - y_obs) ** 2))),
        bias_mg=float(np.mean(y_pred - y_obs)),
        RMSE_log=float(np.sqrt(np.mean(e ** 2))),
        bias_log=float(e.mean()),
        errvar_log=float(e.var()),
        var_ratio_log=float(lp.var() / max(lo.var(), 1e-12)),
        pearson_log=float(pearsonr(lp, lo)[0]) if lp.std() > 1e-9 else np.nan,
        spearman=float(spearmanr(y_pred, y_obs)[0]) if lp.std() > 1e-9 else np.nan,
    )
    # MSE decomposition (log): MSE = bias^2 + (sd_p - r sd_o)^2-type split via Murphy:
    # MSE = bias^2 + (sd_p - sd_o)^2 + 2 sd_p sd_o (1 - r)
    sp, so = lp.std(), lo.std()
    r = out["pearson_log"] if np.isfinite(out["pearson_log"]) else 0.0
    out.update(mse_bias2=float(e.mean() ** 2), mse_scale=float((sp - so) ** 2),
               mse_corr=float(2 * sp * so * (1 - r)))
    if rmse_ref is not None:
        out["Value"] = 1 - out["RMSE_log"] / rmse_ref
    return out


def r_struct_anom(scenes, stations, y_obs, y_pred, clim, clim_glob):
    """Verbatim logic of eval_protocol_v2.r_struct_anom (pooled inter-station anomaly differences)."""
    c = np.log1p(np.array([clim.get(s, clim_glob) for s in stations], float))
    a = np.log1p(np.clip(np.asarray(y_pred, float), 0, 229.0)) - c
    b = np.log1p(np.asarray(y_obs, float)) - c
    scenes = np.asarray(scenes)
    order = np.argsort(scenes, kind="stable")
    s, a, b = scenes[order], a[order], b[order]
    bnd = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    dp, dt = [], []
    for i0, i1 in zip(bnd[:-1], bnd[1:]):
        if i1 - i0 < 2:
            continue
        A, B = a[i0:i1], b[i0:i1]
        ii, jj = np.triu_indices(len(A), 1)
        dp.append(A[ii] - A[jj]); dt.append(B[ii] - B[jj])
    if not dp:
        return np.nan
    dp, dt = np.concatenate(dp), np.concatenate(dt)
    if len(dp) < 5 or dp.std() < 1e-9 or dt.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(dp, dt)[0, 1])


def scene_boot(scenes, fn, nboot=1000, seed=0):
    """Scene-block bootstrap percentile CI of fn(idx)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(scenes), return_inverse=True)
    by = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    v = []
    for _ in range(nboot):
        idx = np.concatenate([by[k] for k in rng.integers(0, len(uniq), len(uniq))])
        x = fn(idx)
        if np.isfinite(x):
            v.append(x)
    return (np.nan, np.nan) if len(v) < 20 else tuple(np.percentile(v, [2.5, 97.5]))


# ---------------------------------------------------------------- dense structure (r_grad)
def sobel_mag(f):
    from scipy.ndimage import sobel
    f = np.nan_to_num(np.asarray(f, np.float32))
    m = np.hypot(sobel(f, axis=1, mode="nearest"), sobel(f, axis=0, mode="nearest"))
    m[~np.isfinite(m)] = 0.0
    return m


def corr_mags(a, b, m):
    if m.sum() < 10:
        return np.nan
    a, b = a[m], b[m]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def grad_dir_cos(f, sat, m):
    """Mean cosine between predicted and satellite gradient VECTORS (direction diagnostic), over m."""
    from scipy.ndimage import sobel
    f = np.nan_to_num(np.asarray(f, np.float32)); s = np.nan_to_num(np.asarray(sat, np.float32))
    fx, fy = sobel(f, axis=1, mode="nearest"), sobel(f, axis=0, mode="nearest")
    sx, sy = sobel(s, axis=1, mode="nearest"), sobel(s, axis=0, mode="nearest")
    num = fx * sx + fy * sy
    den = np.hypot(fx, fy) * np.hypot(sx, sy)
    ok = m & (den > 1e-9)
    if ok.sum() < 10:
        return np.nan
    return float(np.mean(num[ok] / den[ok]))


class SatRef:
    """Scene-normalised GOCI / Sentinel-3 reference fields exactly as RECOMPUTE_rgrad.py builds them."""

    def __init__(self):
        import json
        from dataset.scene import _apply_goci_norm, _apply_olci_norm
        self._gn, self._on = _apply_goci_norm, _apply_olci_norm
        self.g = np.load(DATA_TAI / "goci_cache.npy", mmap_mode="r")
        self.gi = json.load(open(DATA_TAI / "goci_scenes.json"))
        self.o = np.load(DATA_TAI / "olci_cache.npy", mmap_mode="r")
        self.oi = json.load(open(DATA_TAI / "olci_dates.json"))
        self.lake = np.load(DATA_TAI / "goci" / "full" / "lake_meta_taihu.npz")["lake_mask"].astype(bool)
        self._c = {}

    def get(self, scene):
        scene = str(scene)
        if scene in self._c:
            return self._c[scene]
        H, W = self.lake.shape
        if scene in self.gi:
            gr = self.g[self.gi[scene]].astype(np.float32)
        else:
            gr = np.zeros((2, H, W), np.float32)
        d = scene[:8]
        orr = self.o[self.oi[d]].astype(np.float32) if d in self.oi else np.zeros((2, H, W), np.float32)
        gz = self._gn(gr)[0]; gv = gr[1] > 0.5
        oz = self._on(orr)[0]; ov = orr[1] > 0.5
        p = dict(gz=gz, gv=gv, oz=oz, ov=ov, gz_mag=sobel_mag(gz), oz_mag=sobel_mag(oz))
        self._c[scene] = p
        return p

    def scores(self, scene, field):
        """Return r_grad vs GOCI / Sentinel-3 (original metric: Sobel-magnitude Pearson on valid lake
        pixels) and gradient-direction cosines, for one predicted field (any monotone space is fine
        for direction; magnitude metric uses the field as given, like the paper)."""
        p = self.get(scene)
        f = np.asarray(field, np.float32)
        fin = np.isfinite(f)
        mg = self.lake & p["gv"] & fin
        mo = self.lake & p["ov"] & fin
        fm = sobel_mag(f)
        return dict(r_goci=corr_mags(fm, p["gz_mag"], mg), r_s3=corr_mags(fm, p["oz_mag"], mo),
                    dir_goci=grad_dir_cos(f, p["gz"], mg), dir_s3=grad_dir_cos(f, p["oz"], mo),
                    n_goci_px=int(mg.sum()), n_s3_px=int(mo.sum()))
