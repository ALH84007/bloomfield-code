"""
models/dapper_da.py -- Ensemble Kalman Filter DA baseline using the OFFICIAL DAPPER
package (Raanes et al., nansencenter/DAPPER v1.8.1, pip-installed).

The assimilation update is DAPPER's own `EnKF_analysis` and the observation noise is
DAPPER's own `GaussRV` -- imported, not reimplemented. Everything else here is the
application harness (data loading, the leave-one-station-out cycle, the persistence
forecast) which is unavoidable for real, irregularly-sampled data with per-scene station
missingness; DAPPER's own `EnKF.assimilate` is itself exactly such a loop around
`EnKF_analysis` (`dapper/da_methods/ensemble.py`).

Why not the full `HiddenMarkovModel + xp.assimilate` flow: DAPPER's fixed-size `Obs`
operator and regular `Chronology` do not cleanly express per-scene station missingness or
the leave-one-out (never observe the target) protocol this benchmark requires. We
therefore call the official analysis function directly.

Set-up (a genuine forecast+update DA, distinct from the deep imputers CSDI/PriSTI/
ImputeFormer already in the benchmark):
  * State  = per-station log1p(CHL) vector.
  * Forecast = relaxed persistence toward a LEAVE-ONE-OUT spatial climatology (the held-out
    station's prior is a covariance-weighted mean of the OTHER stations' climatology, never
    its own mean -> no self-history leak, matching the field protocol).
  * Analysis = official `EnKF_analysis` assimilating the CURRENT observations of the OTHER
    stations through a Gaussian(distance) background covariance.
  * Leave-one-station-out: one filter per held-out station i; i is never observed.
Scored by CCC on log1p (Tier-1 ruler). Lake-agnostic: pass any lake's split_index.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

# ---- OFFICIAL DAPPER (imported, not reimplemented) ------------------------
from dapper.da_methods.ensemble import EnKF_analysis
from dapper.tools.randvars import GaussRV

import os
DATA = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[1].parent / "data"))


# ---- data / metric glue (not DA) ------------------------------------------
def _haversine(lon, lat):
    R = 6371.0
    lo, la = np.radians(lon), np.radians(lat)
    dlo = lo[:, None] - lo[None, :]; dla = la[:, None] - la[None, :]
    a = np.sin(dla / 2) ** 2 + np.cos(la)[:, None] * np.cos(la)[None, :] * np.sin(dlo / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def _ccc(y, p):
    m = np.isfinite(y) & np.isfinite(p); y, p = y[m], p[m]
    my, mp = y.mean(), p.mean()
    cov = ((y - my) * (p - mp)).mean()
    d = y.var() + p.var() + (my - mp) ** 2
    return float(2 * cov / d) if d > 0 else np.nan


def load(split_path):
    d = pd.read_csv(split_path, usecols=["scene_time_beijing", "station_name",
                    "station_lon", "station_lat", "chl_value", "split"])
    d["y"] = np.log1p(d["chl_value"] * 1000.0)
    piv = d.pivot_table(index="scene_time_beijing", columns="station_name",
                        values="y", aggfunc="first").sort_index()
    split = d.groupby("scene_time_beijing")["split"].first().reindex(piv.index).values
    meta = d.groupby("station_name")[["station_lon", "station_lat"]].first().reindex(piv.columns)
    return piv.values.astype(float), split, meta, piv.index.values, piv.columns.values


# ---- DA cycle (official EnKF_analysis inside) ------------------------------
def run_enkf(Y, D, L, R_obs, gamma, clim, N=25, sigb=0.6, seed=0):
    """LOO ensemble filter; the analysis step is official DAPPER EnKF_analysis. Returns pred[T,S]."""
    rng = np.random.default_rng(seed)
    T, S = Y.shape
    W = np.exp(-D ** 2 / (2 * L ** 2)); np.fill_diagonal(W, 0.0)
    Lb = np.linalg.cholesky(sigb ** 2 * (W + np.eye(S)) + 1e-6 * np.eye(S))   # bg spread
    # no-self-history prior: filter i's prior at station i = LOO spatial climatology
    clim_mat = np.tile(clim, (S, 1))
    for i in range(S):
        w = W[i].copy(); w[i] = 0.0
        clim_mat[i, i] = (w @ clim) / w.sum() if w.sum() > 0 else clim.mean()
    # official DAPPER obs-noise RVs, one per possible #observed (built once per config)
    noise_rv = {k: GaussRV(C=R_obs * np.eye(k)) for k in range(1, S)}

    E = clim_mat[:, None, :] + (rng.standard_normal((S, N, S)) @ Lb.T)        # [i, N, S]
    pred = np.full((T, S), np.nan)
    for t in range(T):
        Ef = gamma * E + (1 - gamma) * clim_mat[:, None, :] \
            + np.sqrt(1 - gamma ** 2) * (rng.standard_normal((S, N, S)) @ Lb.T)
        obs = np.isfinite(Y[t])
        for i in range(S):
            O = obs.copy(); O[i] = False
            Oi = np.where(O)[0]
            if len(Oi) == 0:
                E[i] = Ef[i]; continue
            Eo = Ef[i][:, Oi]                        # obs-space ensemble
            E[i] = EnKF_analysis(Ef[i], Eo, noise_rv[len(Oi)], Y[t, Oi], "Sqrt")
            pred[t, i] = E[i][:, i].mean()
    return pred


def fit_and_run(split_path=DATA / "split_index.csv", ignnk_ref=None):
    """Lake-agnostic. ignnk_ref = that lake's IGNNK CCC (no-self-history static-spatial
    reference) if known, else None."""
    Y, split, meta, scenes, stations = load(split_path)
    D = _haversine(meta["station_lon"].values, meta["station_lat"].values)
    tr, te = split == "train", split == "test"
    clim = np.nanmean(np.where(tr[:, None], Y, np.nan), axis=0)
    obs = np.isfinite(Y)
    tr_e, te_e = tr[:, None] & obs, te[:, None] & obs
    md = np.median(D[D > 0])

    best = (-9, None)
    for L, R_obs, g in itertools.product([0.5 * md, md, 2 * md], [0.02, 0.05, 0.1, 0.3], [0.5, 0.8, 0.95]):
        pred = run_enkf(Y, D, L, R_obs, g, clim)
        c = _ccc(Y[tr_e], pred[tr_e])
        if c > best[0]:
            best = (c, (L, R_obs, g, pred))
    _, (L, R_obs, g, pred) = best
    ccc_te = _ccc(Y[te_e], pred[te_e])
    pred0 = run_enkf(Y, D, L, R_obs, 0.0, clim)          # gamma=0 => no temporal propagation
    ccc_te0 = _ccc(Y[te_e], pred0[te_e])
    # per-station climatology uses the target's own mean -> a self-history REFERENCE.
    clim_ccc = _ccc(Y[te_e], np.broadcast_to(clim, Y.shape)[te_e])
    # standard preds on the SAME test cells all other models score on: raw mg/m3
    # (Y is log1p(chl_mg_m3), so expm1); NaN where DA has no neighbour to assimilate.
    # no-self-history climatology fallback where DA has no observed neighbour to assimilate,
    # so DA is scored on the SAME test cells as every other model (not a NaN-dropped subset).
    S = Y.shape[1]
    clim_fb = np.array([np.nanmean(np.delete(clim, i)) for i in range(S)])
    clim_fb = np.nan_to_num(clim_fb, nan=float(np.nanmean(clim)))
    rows = []
    for t in np.where(te)[0]:
        for i in range(S):
            if np.isfinite(Y[t, i]):                          # observed test truth
                pi = pred[t, i] if np.isfinite(pred[t, i]) else clim_fb[i]
                rows.append((str(scenes[t]), str(stations[i]),
                             float(np.expm1(Y[t, i])), float(np.expm1(pi))))
    preds_df = pd.DataFrame(rows, columns=["scene_time_beijing", "station_name",
                                           "chl_mg_m3", "y_pred"])
    return dict(L=round(L, 1), R_obs=R_obs, gamma=g,
                CCC_test=round(ccc_te, 3), CCC_no_temporal=round(ccc_te0, 3),
                CCC_clim_selfhist=round(clim_ccc, 3), IGNNK_ref=ignnk_ref,
                n_test=int(te_e.sum()), preds_df=preds_df)
