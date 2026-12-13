#!/usr/bin/env python
"""
Fusability tests: WHEN can sparse-station + untrusted-satellite chl fusion work?
Three lakes: tai, chao, hongze.

TEST A -- network adequacy (spatial identifiability): station spacing vs chl
          correlation length.
TEST B -- optical reliability of satellite STRUCTURE vs turbidity: per-scene
          gradient agreement r_t binned by turbidity.
TEST C -- decisive: does satellite 'chl' track sediment/turbidity instead of
          chl on turbid lakes? (GOCI/OLCI-at-station vs in-situ chl/NTU/algae).

Outputs markdown tables + CSVs to benchmarks/outputs/.
No fabrication: whatever the numbers are, they are reported.
"""
import os
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import pearsonr
from scipy.optimize import curve_fit

DATA = os.environ.get("BLOOMFIELD_DATA", "data")   # directory of versioned per-lake inputs
OUT = os.environ.get("BLOOMFIELD_OUT", "outputs")
os.makedirs(OUT, exist_ok=True)

LAKES = ["tai", "chao", "hongze"]
# per-lake column config
CFG = {
    "tai":    {"chl": "CHL",           "alg": "ALG"},
    "chao":   {"chl": "chlorophyll_a", "alg": "algal_density"},
    "hongze": {"chl": "chlorophyll_a", "alg": "algal_density"},
}
MAINT = "维护"       # station_condition value meaning "maintenance"
GOCI_COL = "goci_chl_pixel"   # GOCI chl at the station pixel
OLCI_COL = "olci_chl_pixel"
TOL = pd.Timedelta("3h")      # nearest-time alignment window (in-situ is ~4-hourly)


def haversine_km(lon1, lat1, lon2, lat2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def load_situ(lake):
    c = CFG[lake]
    df = pd.read_csv(f"{DATA}/{lake}/situ/{lake}.csv")
    df = df.rename(columns={c["chl"]: "chl", c["alg"]: "alg"})
    # drop maintenance rows
    if "station_condition" in df.columns:
        df = df[df["station_condition"] != MAINT].copy()
    df["tm"] = pd.to_datetime(df["tm"], errors="coerce")
    df = df.dropna(subset=["tm"])
    for col in ["chl", "NTU", "alg"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # valid chl: strictly positive & finite
    df = df[df["chl"] > 0].copy()
    df["logchl"] = np.log1p(df["chl"])
    df = df.rename(columns={"section_name": "station"})
    return df[["station", "tm", "chl", "logchl", "NTU", "alg"]].sort_values("tm")


def load_meta(lake):
    m = pd.read_csv(f"{DATA}/{lake}/station_meta.csv")
    if "section_name" in m.columns:
        m = m.rename(columns={"section_name": "station",
                              "lon_station": "lon", "lat_station": "lat"})
    else:
        m = m.rename(columns={"station_name": "station",
                              "station_lon": "lon", "station_lat": "lat"})
    return m[["station", "lon", "lat"]].drop_duplicates("station")


def parse_scene_dt(s):
    # "20210531_081530" -> datetime (Beijing local, same clock as in-situ tm)
    return pd.to_datetime(s, format="%Y%m%d_%H%M%S", errors="coerce")


def load_sat(lake, kind):
    col = GOCI_COL if kind == "goci" else OLCI_COL
    df = pd.read_csv(f"{DATA}/{lake}/{kind}_station_features.csv")
    df = df.rename(columns={"station_name": "station", col: "sat"})
    df["scene_dt"] = parse_scene_dt(df["scene_time_beijing"])
    df["sat"] = pd.to_numeric(df["sat"], errors="coerce")
    df = df.dropna(subset=["scene_dt", "sat"])
    df = df[df["sat"] > 0].copy()
    return df[["scene_time_beijing", "scene_dt", "station", "sat"]]


def align_sat_situ(sat, situ):
    """Attach nearest-in-time in-situ chl/NTU/alg to each satellite-at-station row."""
    out = []
    for st, g in sat.groupby("station"):
        s = situ[situ["station"] == st].drop(columns=["station"]).sort_values("tm")
        if s.empty:
            continue
        g = g.sort_values("scene_dt")
        merged = pd.merge_asof(g, s, left_on="scene_dt", right_on="tm",
                               direction="nearest", tolerance=TOL)
        out.append(merged)
    m = pd.concat(out, ignore_index=True)
    m = m.dropna(subset=["chl"])   # require a valid in-situ match within tolerance
    return m


# ------------------------------------------------------------------ TEST A
def test_A():
    rows = []
    curves = []
    for lake in LAKES:
        situ = load_situ(lake)
        meta = load_meta(lake)
        stations = sorted(set(situ["station"]) & set(meta["station"]))
        coord = {r.station: (r.lon, r.lat)
                 for r in meta[meta["station"].isin(stations)].itertuples()}
        # pairwise distances
        pdist = {}
        for a, b in combinations(stations, 2):
            d = haversine_km(coord[a][0], coord[a][1], coord[b][0], coord[b][1])
            pdist[(a, b)] = d
        # nearest-neighbour spacing
        nn = []
        for a in stations:
            ds = [haversine_km(coord[a][0], coord[a][1], coord[b][0], coord[b][1])
                  for b in stations if b != a]
            nn.append(min(ds))
        mean_nn = float(np.mean(nn))
        max_sep = float(max(pdist.values()))

        # chl spatial correlation vs distance (exact tm alignment across stations)
        wide = situ.pivot_table(index="tm", columns="station",
                                values="logchl", aggfunc="mean")
        dd, cc = [], []
        for (a, b), d in pdist.items():
            if a in wide.columns and b in wide.columns:
                pair = wide[[a, b]].dropna()
                if len(pair) >= 30:
                    r = pearsonr(pair[a], pair[b])[0]
                    dd.append(d); cc.append(r)
                    curves.append({"lake": lake, "sta_a": a, "sta_b": b,
                                   "dist_km": round(d, 3), "corr": round(r, 4),
                                   "n_shared": len(pair)})
        dd = np.array(dd); cc = np.array(cc)
        # fit corr = exp(-d / L)  (correlation length L)
        L = np.nan
        if len(dd) >= 3:
            try:
                popt, _ = curve_fit(lambda x, Lp: np.exp(-x / Lp), dd, cc,
                                    p0=[max_sep], bounds=(1e-3, 1e5), maxfev=10000)
                L = float(popt[0])
            except Exception:
                L = np.nan
        rows.append({
            "lake": lake, "n_stations": len(stations),
            "mean_NN_spacing_km": round(mean_nn, 2),
            "max_separation_km": round(max_sep, 2),
            "corr_length_L_km": round(L, 2) if np.isfinite(L) else np.nan,
            "L_over_spacing": round(L / mean_nn, 2) if np.isfinite(L) else np.nan,
            "mean_pair_corr": round(float(np.mean(cc)), 3) if len(cc) else np.nan,
            "n_pairs": len(cc),
        })
    tab = pd.DataFrame(rows)
    pd.DataFrame(curves).to_csv(f"{OUT}/testA_corr_vs_distance.csv", index=False)
    tab.to_csv(f"{OUT}/testA_network_adequacy.csv", index=False)
    return tab


# ------------------------------------------------------------------ TEST B
def scene_gradient_r(sub):
    """r over station-PAIRS of (delta log-insitu-chl, delta log-GOCI)."""
    st = sub["station"].values
    x = sub["logchl"].values            # in-situ log1p chl
    y = np.log1p(sub["sat"].values)     # satellite log1p chl
    dx, dy = [], []
    for i, j in combinations(range(len(st)), 2):
        dx.append(x[i] - x[j]); dy.append(y[i] - y[j])
    dx = np.array(dx); dy = np.array(dy)
    if len(dx) < 2 or np.std(dx) == 0 or np.std(dy) == 0:
        return np.nan
    return pearsonr(dx, dy)[0]


def test_B():
    scene_rows = []
    for lake in LAKES:
        situ = load_situ(lake)
        goci = load_sat(lake, "goci")
        m = align_sat_situ(goci, situ)
        for scene, sub in m.groupby("scene_time_beijing"):
            sub = sub.dropna(subset=["logchl", "sat"])
            sub = sub.drop_duplicates("station")
            if sub["station"].nunique() < 3:
                continue
            r_t = scene_gradient_r(sub)
            if not np.isfinite(r_t):
                continue
            alg_mean = sub["alg"].mean(skipna=True)
            chl_mean = sub["chl"].mean(skipna=True)
            scene_rows.append({
                "lake": lake, "scene": scene, "n_sta": sub["station"].nunique(),
                "r_t": r_t,
                "ntu_mean": sub["NTU"].mean(skipna=True),
                "alg_mean": alg_mean, "chl_mean": chl_mean,
                "alg_chl_ratio": alg_mean / chl_mean if chl_mean and chl_mean > 0 else np.nan,
            })
    sc = pd.DataFrame(scene_rows)
    sc.to_csv(f"{OUT}/testB_scene_gradients.csv", index=False)

    def summarize(df, label):
        d = df.dropna(subset=["r_t", "ntu_mean"])
        if len(d) < 4:
            return None
        q = pd.qcut(d["ntu_mean"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"],
                    duplicates="drop")
        binned = d.groupby(q, observed=True).agg(
            n=("r_t", "size"), mean_r_t=("r_t", "mean"),
            ntu_lo=("ntu_mean", "min"), ntu_hi=("ntu_mean", "max")).reset_index()
        binned.insert(0, "group", label)
        # correlations of scene r_t with drivers
        def safe_r(a, b):
            dd = df[[a, b]].dropna()
            return pearsonr(dd[a], dd[b])[0] if len(dd) >= 5 else np.nan
        corrs = {
            "group": label, "n_scenes": len(d),
            "r(r_t,NTU)": safe_r("r_t", "ntu_mean"),
            "r(r_t,alg_chl_ratio)": safe_r("r_t", "alg_chl_ratio"),
            "r(r_t,alg)": safe_r("r_t", "alg_mean"),
            "mean_r_t_overall": d["r_t"].mean(),
        }
        return binned, corrs

    bin_tabs, corr_tabs = [], []
    for lake in LAKES:
        res = summarize(sc[sc["lake"] == lake], lake)
        if res:
            bin_tabs.append(res[0]); corr_tabs.append(res[1])
    res = summarize(sc, "POOLED")
    if res:
        bin_tabs.append(res[0]); corr_tabs.append(res[1])
    bin_df = pd.concat(bin_tabs, ignore_index=True)
    corr_df = pd.DataFrame(corr_tabs)
    bin_df.to_csv(f"{OUT}/testB_ntu_bins.csv", index=False)
    corr_df.to_csv(f"{OUT}/testB_driver_corrs.csv", index=False)
    return bin_df, corr_df, sc


# ------------------------------------------------------------------ TEST C
def test_C():
    rows = []
    for lake in LAKES:
        situ = load_situ(lake)
        for kind in ["goci", "olci"]:
            sat = load_sat(lake, kind)
            m = align_sat_situ(sat, situ)
            m = m.dropna(subset=["sat", "chl"])
            lsat = np.log1p(m["sat"].values)

            def corr(insitu_col, uselog=True):
                v = m[insitu_col].values.astype(float)
                mask = np.isfinite(v) & (v > 0 if uselog else np.isfinite(v))
                if mask.sum() < 10:
                    return np.nan, int(mask.sum())
                vv = np.log1p(v[mask]) if uselog else v[mask]
                return pearsonr(lsat[mask], vv)[0], int(mask.sum())

            r_chl, n_chl = corr("chl")
            r_ntu, n_ntu = corr("NTU")
            r_alg, n_alg = corr("alg")
            rows.append({
                "lake": lake, "sensor": kind.upper(), "n_pairs": len(m),
                "r_vs_chl": round(r_chl, 3) if np.isfinite(r_chl) else np.nan,
                "r_vs_NTU_turbidity": round(r_ntu, 3) if np.isfinite(r_ntu) else np.nan,
                "r_vs_algae": round(r_alg, 3) if np.isfinite(r_alg) else np.nan,
                "tracks": ("turbidity" if (np.isfinite(r_ntu) and np.isfinite(r_chl)
                           and abs(r_ntu) >= abs(r_chl)) else "chl/algae"),
            })
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/testC_sensor_tracking.csv", index=False)
    return tab


def md(df):
    return df.to_markdown(index=False)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    A = test_A()
    B_bins, B_corr, B_sc = test_B()
    C = test_C()

    print("\n########## TEST A -- Network adequacy ##########")
    print(md(A))
    print("\n########## TEST B -- NTU-binned gradient agreement r_t ##########")
    print(md(B_bins))
    print("\n----- TEST B driver correlations -----")
    print(md(B_corr.round(3)))
    print("\n########## TEST C -- Satellite tracks chl or turbidity? ##########")
    print(md(C))
    print("\nOutputs written to", OUT)
