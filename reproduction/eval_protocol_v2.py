"""eval_protocol_v2.py — the BloomField evaluation protocol.

FOUR RANKED AXES + one sanity check. The axis SET is unchanged from the original design; what is
corrected here is what each axis is referenced to, and at what scale it is allowed to speak.

  AXIS 1  value          1 - RMSE / RMSE_clim
                         reference: per-station climatology from the TRAINING window (out-of-sample)
                         null 0.  Scored at held-out stations in log1p space.

  AXIS 2  structure      r_struct^anom -- Pearson of predicted vs true inter-station ANOMALY
          (truth)        differences, per-station training climatology removed from both sides.
                         reference: station truth.  Null is NOT zero and NOT constant: it is measured
                         per lake from zero-skill references and reported alongside.
                         SCOPE: certifies nothing below the station spacing of that lake.

  AXIS 3  structure      r_grad - permutation floor, per sensor.
          (dense-signal  reference: the satellite's own reproducible structure.  This axis is licensed
           recovery)     by the same-sensor ceiling (RECOMPUTE_ceiling.py): GOCI reproduces its own
                         fine structure at excess +0.19..+0.22 over the floor, so agreement with it is
                         recovery of a real signal, not agreement with noise.  It does NOT establish
                         physical correctness -- a systematic retrieval artefact is equally
                         reproducible, and the second sensor does not confirm it.
                         GOCI floor is ~0.002-0.006 (readable raw); Sentinel-3 floor is 0.12-0.18 and
                         MUST be subtracted.  Joined from RECOMPUTE_rgrad.csv.

  AXIS 4  decision       BSS = 1 - BS / BS_ref, plus a relative economic value curve over the full
                         cost-loss range.  reference: per-station bloom rate from the TRAINING window
                         -- matched in strength to axis 1.  Using the TEST-window rate makes the
                         reference an in-sample oracle while axis 1's is fitted in the past; that
                         mismatch alone drives the sign of the value/decision comparison, so the two
                         references must share a convention.  No fixed cost ratio is assumed.

  SANITY  sigma honesty  MSDR = mean(z^2) -> 1, reported as the worst-case exceedance distortion
                         max_u |Phi(u) - Phi(u/sqrt(MSDR))|.  NOT a ranking axis: six constructions of
                         the predictive scale were tested and none resolved per-cell uncertainty, so
                         there is nothing to rank.

Axis 2 and axis 3 must be read together: a gradient-consistency objective can drive axis 3 up while
axis 2 falls (see the lambda ablation): the field is over-fitted to one reference.  Neither axis
alone detects it.

Usage:  python eval_protocol_v2.py [--lakes tai chao hongze] [--nboot 2000]
"""
import argparse, glob, re
from pathlib import Path
from _paths import INPUTS, RUNS

import numpy as np, pandas as pd
from scipy.stats import norm

ROOT = INPUTS / "predictions/submitted"
DATA = INPUTS / "data/submitted"
OUT = RUNS / "paper"
PHYS_MAX, THETA = 229.0, 12.0
CLIM_SLUG = "climate_mean"
DIFFUSION = ("diffrecon", "sda", "fm", "pristi")
# Zero-skill references. Their values ARE the measured nulls of axes 1-2; they are not competitors.
DEGENERATE = {
    CLIM_SLUG: "per-station climatology (constant in time)",
    "gp_c1": "leave-one-out neighbour-mean smoother",
    "kriging_ok": "ordinary kriging",
    "idw_p2": "inverse-distance weighting",
}
# Median nearest-neighbour station spacing (km); the scope limit of axis 2.
SPACING_KM = {"tai": 12.6, "chao": 7.8, "hongze": 11.2}

# Prediction files written under a second name for the same run. "preds_ignnk_s*.csv" is
# byte-identical to "preds_ignnk_c1_s*.csv" in all three lakes; keeping both would enter one model
# twice in every leaderboard. We keep the "_c1" form because every other model names its config.
ALIASES = {"ignnk"}


# ------------------------------------------------------------------ loading
def _base(fn):
    return re.sub(r"_s\d+$", "", re.sub(r"^preds_", "", Path(fn).stem))


# Benchmark window ends 2024-12-31. A few Chao/Hongze test scenes leaked into 2025-02/03; we drop
# them so the evaluation matches the stated 2021--2024 window.
SCENE_MAX = "20250101"


def _load_group(files):
    """Seed-mean predictions paired on (scene, station)."""
    wide = None
    for i, fn in enumerate(sorted(files)):
        df = pd.read_csv(fn)
        tcol = "chl_mg_m3" if "chl_mg_m3" in df.columns else ("y_true" if "y_true" in df.columns else None)
        if tcol is None or "y_pred" not in df.columns:
            return None
        df = df[df["scene_time_beijing"].astype(str) < SCENE_MAX]
        df = df.dropna(subset=[tcol, "y_pred"]).rename(columns={tcol: "_t", "y_pred": f"p{i}"})
        key = ["scene_time_beijing", "station_name"]
        wide = df[key + ["_t", f"p{i}"]].drop_duplicates(key) if wide is None else wide.merge(
            df[key + [f"p{i}"]].drop_duplicates(key), on=key, how="inner")
    if wide is None or len(wide) < 200:
        return None
    pc = [c for c in wide.columns if re.fullmatch(r"p\d+", c)]
    wide["mu_raw"] = np.clip(wide[pc].values.astype(float).mean(1), 0, PHYS_MAX)
    wide["n_seeds"] = len(pc)
    return wide


def training_reference(lake):
    """Out-of-sample per-station references, both fitted on the TRAINING window only.

    Returns (clim_mg_m3 by station, bloom_rate by station, global fallbacks).
    """
    si = pd.read_csv(DATA / lake / "split_index.csv")
    tr = si[si["split"] == "train"].copy()
    tr["chl"] = tr["chl_value"] * 1000.0                      # mg/L -> mg/m3
    tr = tr.dropna(subset=["chl"])
    clim = tr.groupby("station_name")["chl"].mean().to_dict()
    rate = tr.assign(ev=(tr["chl"] >= THETA).astype(float)).groupby("station_name")["ev"].mean().to_dict()
    return clim, rate, float(tr["chl"].mean()), float((tr["chl"] >= THETA).mean())


# ------------------------------------------------------------------ sigma
def sigma_crossfit(resid, scenes):
    """Temporally blocked 2-fold cross-fit residual scale.

    Temporal, not random, blocks: random folds place adjacent times at the same station on both sides
    of the split, which is the leakage the benchmark's split design exists to avoid. Constant within a
    block -- no conditional construction was found that resolved per-cell uncertainty.
    """
    t = pd.to_datetime(pd.Series(scenes).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    blk = (t > t.median()).to_numpy().astype(int)
    sig = np.empty(len(resid))
    for k in (0, 1):
        tr = blk == (1 - k)
        if tr.sum() < 30:
            tr = np.ones(len(resid), bool)
        sig[blk == k] = max(np.std(resid[tr]), 1e-6)
    return sig


_U = np.linspace(0.01, 4.0, 4000)


def max_dp(msdr):
    """Worst-case distortion a misspecified scale induces in any exceedance probability."""
    if not np.isfinite(msdr) or msdr <= 0:
        return np.nan
    k = np.sqrt(msdr)
    return float(np.max(np.abs(norm.cdf(_U) - norm.cdf(_U / k))))


# ------------------------------------------------------------------ axes
def r_struct_anom(scenes, yt_a, mu_a):
    """Axis 2: Pearson of predicted vs true inter-station ANOMALY differences, pooled over scenes.

    Anomalies break the exact -1 identity that a leave-one-out neighbour mean otherwise produces
    (mu_i - mu_j = -(y_i - y_j)/(n-1)); they do not centre the null, which is why the null is measured
    per lake rather than assumed.
    """
    order = np.argsort(scenes, kind="stable")
    s, a, b = np.asarray(scenes)[order], mu_a[order], yt_a[order]
    bnd = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    dp, dt = [], []
    for i0, i1 in zip(bnd[:-1], bnd[1:]):
        if i1 - i0 < 2:
            continue
        A, B = a[i0:i1], b[i0:i1]
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                dp.append(A[i] - A[j]); dt.append(B[i] - B[j])
    if len(dp) < 5:
        return np.nan
    dp, dt = np.asarray(dp), np.asarray(dt)
    if dp.std() < 1e-9 or dt.std() < 1e-9:
        return np.nan          # a field constant in time has no anomaly: correctly undefined
    return float(np.corrcoef(dp, dt)[0, 1])


def relative_value(p, event, base_rate, ratios):
    """Axis 4 companion: relative economic value over the cost-loss ratio (Murphy 1977; Richardson 2000).

    For each C/L the forecast is acted on when p >= C/L. Value is referenced to the better of the two
    trivial policies (always act / never act), so a system that cannot beat 'always alert' scores <= 0
    by construction -- which is the question a fixed cost ratio cannot answer.
    """
    out = []
    for r in ratios:
        act = p >= r
        # expected expense per unit loss: C/L per action, 1 per missed event
        e_f = r * act.mean() + (event * (~act)).mean()
        e_clim = min(r, base_rate)                      # always act, or never act
        e_perf = r * base_rate                          # act exactly on events
        denom = e_clim - e_perf
        out.append(np.nan if abs(denom) < 1e-12 else float((e_clim - e_f) / denom))
    return out


# ------------------------------------------------------------------ bootstrap
def scene_bootstrap(scenes, fn, nboot, seed=0):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(scenes, return_inverse=True)
    idx_by = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    vals = []
    for _ in range(nboot):
        idx = np.concatenate([idx_by[k] for k in rng.integers(0, len(uniq), len(uniq))])
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    return (np.nan, np.nan) if len(vals) < 20 else tuple(np.percentile(vals, [2.5, 97.5]))


# ------------------------------------------------------------------ main
def run(lakes, nboot, ratios):
    rows, vrows = [], []
    for lake in lakes:
        d = ROOT / lake
        groups = {}
        for fn in sorted(glob.glob(str(d / "preds_*.csv"))):
            b = _base(fn)
            if b in ALIASES:      # legacy duplicate of another group; see ALIASES
                continue
            groups.setdefault(b, []).append(fn)
        if CLIM_SLUG not in groups:
            print(f"[{lake}] no {CLIM_SLUG}; skipped"); continue

        clim_by_stn, rate_by_stn, clim_glob, rate_glob = training_reference(lake)

        # Axis-1 reference: the climatology model's own RMSE, scored identically to every model.
        cw = _load_group(groups[CLIM_SLUG])
        yt_c, mu_c = np.log1p(cw["_t"].values), np.log1p(cw["mu_raw"].values)
        rmse_ref = float(np.sqrt(np.mean((yt_c - mu_c) ** 2)))
        # Axis-4 reference: per-station TRAINING bloom rate -- same out-of-sample convention as axis 1.
        st_c = cw["station_name"].values
        ev_c = (cw["_t"].values >= THETA).astype(float)
        p_ref = np.array([rate_by_stn.get(s, rate_glob) for s in st_c], float)
        bs_ref = float(np.mean((p_ref - ev_c) ** 2))
        print(f"[{lake}] RMSE_ref={rmse_ref:.4f}  BS_ref={bs_ref:.4f}  "
              f"(both fitted on the training window)  base rate(test)={ev_c.mean():.3f}")

        for base, files in sorted(groups.items()):
            w = _load_group(files)
            if w is None:
                continue
            scenes = w["scene_time_beijing"].values
            stn = w["station_name"].values
            yt, mu = np.log1p(w["_t"].values), np.log1p(w["mu_raw"].values)
            ev = (w["_t"].values >= THETA).astype(float)
            sig = sigma_crossfit(yt - mu, scenes)
            p = 1.0 - norm.cdf((np.log1p(THETA) - mu) / sig)

            rmse = float(np.sqrt(np.mean((yt - mu) ** 2)))
            bs = float(np.mean((p - ev) ** 2))
            msdr = float(np.mean(((yt - mu) / sig) ** 2))

            clim = np.log1p(np.array([clim_by_stn.get(s, clim_glob) for s in stn], float))
            ok = np.isfinite(clim)
            rsa = r_struct_anom(scenes[ok], (yt - clim)[ok], (mu - clim)[ok])

            lo_r, hi_r = scene_bootstrap(
                scenes, lambda ix: 1 - np.sqrt(np.mean((yt[ix] - mu[ix]) ** 2)) / rmse_ref, nboot)
            lo_s, hi_s = scene_bootstrap(
                scenes[ok], lambda ix: r_struct_anom(scenes[ok][ix], (yt - clim)[ok][ix],
                                                     (mu - clim)[ok][ix]), max(nboot // 8, 100))

            rows.append(dict(
                lake=lake, model=base, n_seeds=int(w["n_seeds"].iloc[0]), n=len(yt),
                value_skill=1 - rmse / rmse_ref, value_lo=lo_r, value_hi=hi_r,
                r_struct_anom=rsa, r_struct_lo=lo_s, r_struct_hi=hi_s,
                struct_scope_km=SPACING_KM.get(lake, np.nan),
                BSS=1 - bs / bs_ref, MSDR=msdr, max_dp=max_dp(msdr), RMSE=rmse,
                family="diffusion" if base.split("_")[0] in DIFFUSION else (
                    "degenerate" if base in DEGENERATE else "model"),
                note=DEGENERATE.get(base, "")))
            for r, v in zip(ratios, relative_value(p, ev, float(ev.mean()), ratios)):
                vrows.append(dict(lake=lake, model=base, cost_loss=r, rel_value=v))

    df = pd.DataFrame(rows)
    # Axis 3 is produced by RECOMPUTE_rgrad.py (it needs the field dumps); join its excess columns.
    rg = OUT / "RECOMPUTE_rgrad.csv"
    if rg.exists():
        g = pd.read_csv(rg)
        gc = next((c for c in g.columns if c.startswith("r_grad_goci")
                   and not any(x in c for x in ("lo", "hi", "perm", "common"))), None)
        oc = next((c for c in g.columns if c.startswith("r_grad_olci")
                   and not any(x in c for x in ("lo", "hi", "perm", "common"))), None)
        gf = next((c for c in g.columns if "goci" in c and "perm" in c), None)
        of = next((c for c in g.columns if "olci" in c and "perm" in c), None)
        if all(v is not None for v in (gc, oc, gf, of)):
            g["dense_recovery_goci"] = g[gc] - g[gf]
            g["dense_recovery_olci"] = g[oc] - g[of]
            # Axis 3 proper: structure counts only where BOTH sensors corroborate it. Ranking on a
            # single sensor rewards reproducing that sensor, which the lambda ablation shows can be
            # driven at will at the cost of everything else; the min is the corroborated part and is
            # the quantity the benchmark's argument actually licenses. The per-sensor columns are
            # kept as diagnostics precisely so single-reference over-fitting (high GOCI, zero Sen-3) shows.
            g["dense_recovery_two"] = g[["dense_recovery_goci", "dense_recovery_olci"]].min(axis=1)
            df = df.merge(g[["lake", "model", gc, oc, gf, of, "dense_recovery_two",
                             "dense_recovery_goci", "dense_recovery_olci"]],
                          on=["lake", "model"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "eval_protocol_v2.csv", index=False)
    pd.DataFrame(vrows).to_csv(OUT / "eval_protocol_value_curve.csv", index=False)
    return df, pd.DataFrame(vrows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lakes", nargs="*", default=["tai", "chao", "hongze"])
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    ratios = np.round(np.concatenate([np.arange(0.02, 0.20, 0.02),
                                      np.arange(0.20, 0.85, 0.05)]), 3)
    df, vc = run(a.lakes, a.nboot, ratios)

    pd.set_option("display.width", 240)
    for lake in a.lakes:
        s = df[df.lake == lake]
        if s.empty:
            continue
        print(f"\n===== {lake}: zero-skill references (these values ARE the nulls) =====")
        print(s[s.family == "degenerate"][["model", "value_skill", "BSS", "r_struct_anom",
                                           "MSDR", "note"]].round(4).to_string(index=False))
        r = s[s.family != "degenerate"].nlargest(10, "value_skill")
        cols = ["model", "n_seeds", "value_skill", "value_lo", "value_hi", "BSS",
                "r_struct_anom", "MSDR", "max_dp"]
        cols += [c for c in ("dense_recovery_goci", "dense_recovery_olci") if c in r.columns]
        print(f"\n===== {lake}: top 10 by value skill "
              f"(axis 2 certifies only >= {SPACING_KM.get(lake,'?')} km) =====")
        print(r[cols].round(4).to_string(index=False))
        v = vc[(vc.lake == lake) & (vc.model.isin(r.model.head(3)))]
        if len(v):
            pos = v[v.rel_value > 0]
            print(f"  relative economic value > 0 for {len(pos)}/{len(v)} (model, C/L) pairs among the "
                  f"top-3 value models; max V = {v.rel_value.max():.3f}")
    print(f"\n[saved] {OUT/'eval_protocol_v2.csv'} and {OUT/'eval_protocol_value_curve.csv'}")
