#!/usr/bin/env python3
"""
Bailey & Werdell (2006)-style match-up robustness re-analysis.

Central claim under test: operational L2 satellite chlorophyll products
(GOCI-II GK2B; Sentinel-3 OLCI CHL_NN) do NOT track in-situ chlorophyll
MAGNITUDE over three turbid eutrophic lakes (Pearson r ~ 0). A reviewer
argued the r~0 might be an artifact of a thin single-nearest-pixel,
loose-time match-up. This script recomputes the station match-up
correlation under progressively stricter protocols and reports whether
r~0 survives.

Uses ONLY the cached L2 chl products (no reflectance / no NDCI / FAI).

Protocols (window half-size k; box = (2k+1)x(2k+1)):
  * 1x1  : k=0, single nearest pixel (baseline sanity check).
  * 3x3  : k=1, Bailey-Werdell box.
  * 5x5  : k=2, Bailey-Werdell box.
For 3x3/5x5:
  * require valid-pixel fraction >= 0.5 within the (clipped) box;
  * homogeneity filter: coefficient of variation CV = std/mean of valid
    box pixels <= 0.15 (reported WITH and WITHOUT the CV filter);
  * satellite value = MEDIAN of valid box pixels.
Temporal criterion (both sensors): |t_sat - t_insitu| <= 180 min.

GOCI cache channel 0 is log1p(chl); converted to linear via expm1 before
windowing/median. OLCI values are linear mg/m3.

OLCI QC variant (reported WITH and WITHOUT): the operational CHL_NN
product already sets flagged pixels to NaN (the cache "valid mask" == chl
finite & >0). The extra QC additionally drops box pixels with high
retrieval uncertainty (chl_err/chl > 1.0). GOCI has no separate QC layer
(the product mask is its QC), so GOCI QC is reported as N/A.

For each protocol we report: n (matched pairs), raw Pearson r,
log1p Pearson r, Spearman rank r.
"""
import os, re, json, glob
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

DATA = os.environ.get("BLOOMFIELD_DATA", "data")   # directory of versioned per-lake inputs
OUT_CSV = os.path.join(os.environ.get("BLOOMFIELD_OUT", "outputs"), "matchup_bw.csv")

LAKES = ["tai", "chao", "hongze"]
TIME_TOL_MIN = 180.0     # Bailey-Werdell temporal window
VALID_FRAC_MIN = 0.5     # >=50% valid pixels in box
CV_MAX = 0.15            # homogeneity threshold
OLCI_RELERR_MAX = 1.0    # QC: drop pixels with chl_err/chl > this


# ----------------------------------------------------------------------
def parse_olci_npz_time(path):
    """Beijing date string + Beijing datetime from OLCI WFR filename (UTC)."""
    m = re.search(r"_(\d{8})T(\d{6})_", os.path.basename(path))
    dt_utc = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    dt_bj = dt_utc + timedelta(hours=8)
    return dt_bj.strftime("%Y%m%d"), dt_bj


def build_insitu(lake):
    """One row per unique in-situ observation (station, station_time)."""
    df = pd.read_csv(os.path.join(DATA, lake, "split_index.csv"))
    df = df[df["scene_time_beijing"].astype(str) < "20250101"]  # 2021-2024 window only
    df["abs_dt"] = df["delta_t_min"].abs()
    # closest-in-time GOCI scene per in-situ observation
    idx = df.groupby(["station_name", "station_time"])["abs_dt"].idxmin()
    obs = df.loc[idx, ["station_name", "station_time", "grid_row", "grid_col",
                       "chl_value", "scene_time_beijing", "abs_dt"]].copy()
    obs = obs.rename(columns={"scene_time_beijing": "goci_scene",
                              "abs_dt": "goci_dt_min"})
    obs["truth_mgm3"] = obs["chl_value"] * 1000.0
    obs["st_dt"] = pd.to_datetime(obs["station_time"])
    obs["bdate"] = obs["st_dt"].dt.strftime("%Y%m%d")
    obs = obs.reset_index(drop=True)
    return obs


def box_value(arr, mask, r, c, k, cv_filter):
    """
    Return median of valid box pixels or np.nan.
    arr  : 2D linear chl
    mask : 2D bool valid
    k    : half window (0 => single pixel)
    Applies BW valid-fraction (k>0) and optional CV filter (k>0).
    """
    H, W = arr.shape
    if k == 0:
        if 0 <= r < H and 0 <= c < W and mask[r, c]:
            return float(arr[r, c])
        return np.nan
    r0, r1 = max(0, r - k), min(H, r + k + 1)
    c0, c1 = max(0, c - k), min(W, c + k + 1)
    sub = arr[r0:r1, c0:c1]
    sm = mask[r0:r1, c0:c1]
    ntot = sub.size
    vals = sub[sm]
    if ntot == 0 or vals.size == 0:
        return np.nan
    if vals.size / ntot < VALID_FRAC_MIN:
        return np.nan
    if cv_filter:
        m = vals.mean()
        if m <= 0:
            return np.nan
        cv = vals.std() / m
        if cv > CV_MAX:
            return np.nan
    return float(np.median(vals))


# ----------------------------------------------------------------------
def extract_goci(lake, obs):
    """Return dict protocol_key -> (sat_median linear per obs)."""
    gc = np.load(os.path.join(DATA, lake, "goci_cache.npy"), mmap_mode="r")
    scenes = json.load(open(os.path.join(DATA, lake, "goci_scenes.json")))
    # protocols: (name, k, cv_filter)
    protos = [("1x1", 0, False), ("3x3", 1, False), ("3x3_cv", 1, True),
              ("5x5", 2, False), ("5x5_cv", 2, True)]
    out = {p[0]: np.full(len(obs), np.nan) for p in protos}
    # group obs by goci scene row to load each scene once
    obs_rows = []
    for i, r in obs.iterrows():
        key = str(r["goci_scene"])
        row = scenes.get(key)
        if row is None or r["goci_dt_min"] > TIME_TOL_MIN:
            obs_rows.append(None)
        else:
            obs_rows.append(int(row))
    by_scene = defaultdict(list)
    for i, sr in enumerate(obs_rows):
        if sr is not None:
            by_scene[sr].append(i)
    for sr, idxs in by_scene.items():
        ch0 = np.asarray(gc[sr, 0]).astype(np.float32)
        mask = np.asarray(gc[sr, 1]).astype(np.float32) > 0
        lin = np.expm1(ch0)               # log1p -> linear mg/m3
        lin = np.where(np.isfinite(lin), lin, np.nan)
        for i in idxs:
            rr = int(obs.iloc[i]["grid_row"]); cc = int(obs.iloc[i]["grid_col"])
            for name, k, cvf in protos:
                out[name][i] = box_value(lin, mask, rr, cc, k, cvf)
    return out


def extract_olci(lake, obs):
    """
    Return dict (proto, qc) -> array of sat medians. qc in {'noqc','qc'}.
    Uses scene_npz (the cached per-scene L2 product) so QC layers
    (chl_err, obs_mask, wqsf) are available.
    """
    npzs = glob.glob(os.path.join(DATA, lake, "sentinel", "**", "scene_npz", "*.npz"),
                     recursive=True)
    d2n = defaultdict(list)
    for p in npzs:
        bd, dt = parse_olci_npz_time(p)
        d2n[bd].append((dt, p))
    protos = [("1x1", 0, False), ("3x3", 1, False), ("3x3_cv", 1, True),
              ("5x5", 2, False), ("5x5_cv", 2, True)]
    out = {(p[0], q): np.full(len(obs), np.nan)
           for p in protos for q in ("noqc", "qc")}
    # choose one npz per in-situ obs: same Beijing date, closest overpass,
    # within TIME_TOL_MIN
    chosen = [None] * len(obs)
    for i, r in obs.iterrows():
        cands = d2n.get(r["bdate"], [])
        if not cands:
            continue
        st = r["st_dt"]
        best = None; bestdt = None
        for dt, p in cands:
            dm = abs((dt - st).total_seconds()) / 60.0
            if dm <= TIME_TOL_MIN and (bestdt is None or dm < bestdt):
                bestdt = dm; best = p
        chosen[i] = best
    # group by file to load once
    by_file = defaultdict(list)
    for i, p in enumerate(chosen):
        if p is not None:
            by_file[p].append(i)
    for p, idxs in by_file.items():
        d = np.load(p)
        chl = d["chl"].astype(np.float32)
        err = d["chl_err"].astype(np.float32)
        obsm = d["obs_mask"] > 0
        # base valid = operational CHL_NN valid pixels (finite & >0) within obs
        base = np.isfinite(chl) & (chl > 0) & obsm
        chl_l = np.where(base, chl, np.nan)
        # QC valid: additionally drop high relative retrieval error
        with np.errstate(invalid="ignore", divide="ignore"):
            relerr = np.where(base & np.isfinite(err), err / chl, np.inf)
        qc = base & np.isfinite(err) & (relerr <= OLCI_RELERR_MAX)
        for i in idxs:
            rr = int(obs.iloc[i]["grid_row"]); cc = int(obs.iloc[i]["grid_col"])
            for name, k, cvf in protos:
                out[(name, "noqc")][i] = box_value(chl_l, base, rr, cc, k, cvf)
                out[(name, "qc")][i] = box_value(chl_l, qc, rr, cc, k, cvf)
    return out


# ----------------------------------------------------------------------
def corrs(sat, truth):
    sat = np.asarray(sat, float); truth = np.asarray(truth, float)
    m = np.isfinite(sat) & np.isfinite(truth) & (truth > 0) & (sat > 0)
    n = int(m.sum())
    if n < 5:
        return n, np.nan, np.nan, np.nan
    s = sat[m]; t = truth[m]
    pr = pearsonr(s, t)[0]
    pl = pearsonr(np.log1p(s), np.log1p(t))[0]
    sp = spearmanr(s, t)[0]
    return n, pr, pl, sp


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows = []
    proto_names = ["1x1", "3x3", "3x3_cv", "5x5", "5x5_cv"]
    for lake in LAKES:
        print(f"[{lake}] building in-situ match-up set ...", flush=True)
        obs = build_insitu(lake)
        truth = obs["truth_mgm3"].values
        print(f"[{lake}] n in-situ obs = {len(obs)}", flush=True)

        # GOCI
        print(f"[{lake}] extracting GOCI windows ...", flush=True)
        g = extract_goci(lake, obs)
        for pn in proto_names:
            n, pr, pl, sp = corrs(g[pn], truth)
            rows.append(dict(lake=lake, sensor="GOCI", protocol=pn,
                             cv_filter=("cv" in pn), qc="NA",
                             n=n, pearson_raw=pr, pearson_log1p=pl, spearman=sp))

        # OLCI
        print(f"[{lake}] extracting OLCI windows ...", flush=True)
        o = extract_olci(lake, obs)
        for pn in proto_names:
            for q in ("noqc", "qc"):
                n, pr, pl, sp = corrs(o[(pn, q)], truth)
                rows.append(dict(lake=lake, sensor="OLCI", protocol=pn,
                                 cv_filter=("cv" in pn), qc=q,
                                 n=n, pearson_raw=pr, pearson_log1p=pl,
                                 spearman=sp))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False)
    print("\nWROTE", OUT_CSV)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
