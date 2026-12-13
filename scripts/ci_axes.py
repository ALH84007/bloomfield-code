"""scripts/ci_axes.py — first-principles evaluation for a (mu, sigma) field predictor
WITHOUT field truth.

Truth exists only at held-out stations, so we score the predictive DISTRIBUTION there
with proper scoring rules (a confident-but-wrong field must lose to an honest-uncertain
one). Every model — point or probabilistic — is given a split-conformal sigma from its
leave-one-out station residuals (2-fold scene cross-fit, so sigma is not fit and scored on
the same cells), and is then scored as N(mu, sigma) on the log1p scale:

  PRIMARY   CRPS         proper score of the distribution = calibrated accuracy in one number
  DECISION  Brier / Brier_c  proper score of the bloom-warning product P(CHL >= theta),
                            plain and miss-cost-weighted (c = C_miss/C_fa)
  SANITY    PICP         coverage of the 1-alpha interval — is sigma honest at the stations
  DIAG      CCC, r_struct, CSI   diagnostics only, NEVER used to rank

Lower CRPS / Brier is better; PICP should sit near 1-alpha. Multi-seed preds are grouped
and averaged; scene-block bootstrap gives 95% CIs. Identical across lakes/servers -> results
are directly comparable.

  python scripts/ci_axes.py [--n-boot 2000] [--theta 12] [--alpha 0.1] [--cost 5]
"""
import argparse, glob, re, sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).parents[1]))
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
PHYS_MAX = 229.0
_SQRT_PI_INV = 1.0 / np.sqrt(np.pi)


# ---- proper scores (log1p scale) ------------------------------------------
def _crps_gaussian(y, mu, sig):
    """Closed-form CRPS of N(mu, sig) against scalar truth y (arrays). Lower is better."""
    sig = np.maximum(sig, 1e-6)
    z = (y - mu) / sig
    return float(np.mean(sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - _SQRT_PI_INV)))


def _brier(y_event, p):
    return float(np.mean((p - y_event) ** 2))


def _brier_cost(y_event, p, c):
    """Miss-cost-weighted Brier: weight the term by c on true-bloom cells, 1 otherwise."""
    w = np.where(y_event > 0, c, 1.0)
    return float(np.sum(w * (p - y_event) ** 2) / np.sum(w))


def _ccc(yt, mu):
    if len(yt) < 3:
        return np.nan
    rho = np.corrcoef(yt, mu)[0, 1]
    return float(2 * rho * yt.std() * mu.std() /
                 (yt.var() + mu.var() + (yt.mean() - mu.mean()) ** 2 + 1e-12))


def _r_struct(scenes, stations, yt, mu):
    """Truth-anchored structure DIAGNOSTIC: corr of predicted vs true inter-station log-diffs,
    pooled over scenes (held-out station pairs). Not used to rank."""
    dp, dt = [], []
    for s in pd.unique(scenes):
        m = scenes == s
        if m.sum() < 2:
            continue
        a, b = mu[m], yt[m]
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                dp.append(a[i] - a[j]); dt.append(b[i] - b[j])
    if len(dp) < 5:
        return np.nan
    dp, dt = np.array(dp), np.array(dt)
    if dp.std() < 1e-9 or dt.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(dp, dt)[0, 1])


# ---- split-conformal sigma (2-fold scene cross-fit) -----------------------
def _conformal_sigma(resid, scenes, seed=0):
    """Per-cell sigma from the OTHER fold's residual scale -> no fit/score leakage."""
    uniq = pd.unique(scenes)
    rng = np.random.default_rng(seed)
    fold_of = {s: int(rng.integers(0, 2)) for s in uniq}
    f = np.array([fold_of[s] for s in scenes])
    sig = np.empty(len(resid))
    for k in (0, 1):
        other = resid[f == 1 - k]
        scale = np.std(other) if other.size > 5 else np.std(resid)
        sig[f == k] = max(scale, 1e-6)
    return sig


# ---- preds loading (multi-seed grouped, paired on cells) ------------------
# point predictors: score a station value but do NOT produce a whole-lake field ->
# reported but flagged field=0 so they never head the field-task ranking (protocol POINT_METHODS)
_POINT_ONLY = ("ridge", "linear", "xgboost", "lightgbm", "gbm", "time_persistence", "persistence")


def _is_field(base):
    return 0 if base.split("_")[0] in _POINT_ONLY or base in _POINT_ONLY else 1


def _base(fn):
    return re.sub(r"_s\d+$", "", re.sub(r"^preds_", "", Path(fn).stem))


def _load_group(files):
    wide = None
    for i, fn in enumerate(files):
        df = pd.read_csv(fn)
        tcol = "chl_mg_m3" if "chl_mg_m3" in df.columns else ("y_true" if "y_true" in df.columns else None)
        if tcol is None or "y_pred" not in df.columns or "scene_time_beijing" not in df.columns:
            continue
        df = df.dropna(subset=[tcol, "y_pred"])
        key = ["scene_time_beijing"] + (["station_name"] if "station_name" in df.columns else [])
        cols = key + (["_t"] if wide is None else []) + [f"p{i}"]
        df = df.rename(columns={tcol: "_t", "y_pred": f"p{i}"})[cols].drop_duplicates(key)
        wide = df if wide is None else wide.merge(df, on=key, how="inner")
    if wide is None or len(wide) < 50:
        return None
    pcols = [c for c in wide.columns if re.fullmatch(r"p\d+", c)]
    y_true = wide["_t"].values.astype(float)
    mu_raw = np.clip(wide[pcols].values.astype(float).mean(axis=1), 0, PHYS_MAX)   # seed-mean
    st = wide["station_name"].values if "station_name" in wide.columns else np.zeros(len(wide))
    return (wide["scene_time_beijing"].values, st, y_true, mu_raw, len(pcols))


# ---- one model's metrics --------------------------------------------------
def _rank_metrics(scenes, y_true, mu_raw, theta, alpha, cost):
    """The proper-score rankers only (fast; safe to call inside the bootstrap)."""
    yt = np.log1p(y_true); mu = np.log1p(mu_raw)
    sig = _conformal_sigma(yt - mu, scenes)
    event = (y_true >= theta).astype(float)
    p_ex = 1.0 - norm.cdf((np.log1p(theta) - mu) / sig)
    z = norm.ppf(1 - alpha / 2)
    return dict(CRPS=_crps_gaussian(yt, mu, sig),
                Brier=_brier(event, p_ex),
                Brier_c=_brier_cost(event, p_ex, cost),
                PICP=float(np.mean(np.abs(yt - mu) <= z * sig)))


def _diagnostics(scenes, stations, y_true, mu_raw, theta):
    """Diagnostics — computed ONCE on the point estimate, never bootstrapped or ranked."""
    yt = np.log1p(y_true); mu = np.log1p(mu_raw); event = (y_true >= theta).astype(float)
    csi_tp = ((mu >= np.log1p(theta)) & (event > 0)).sum()
    csi_u = ((mu >= np.log1p(theta)) | (event > 0)).sum()
    return dict(CCC=_ccc(yt, mu),
                r_struct=_r_struct(scenes, stations, yt, mu),
                CSI=float(csi_tp / csi_u) if csi_u else np.nan)


def main(n_boot, theta, alpha, cost, seed):
    rng = np.random.default_rng(seed)
    groups = {}
    for fn in sorted(glob.glob(str(OUT / "preds_*.csv"))):
        groups.setdefault(_base(fn), []).append(fn)
    RANK = ["CRPS", "Brier", "Brier_c", "PICP"]
    rows = []
    for base, files in sorted(groups.items()):
        g = _load_group(files)
        if g is None:
            continue
        scenes, stations, y_true, mu_raw, nsd = g
        pt = _rank_metrics(scenes, y_true, mu_raw, theta, alpha, cost)
        dg = _diagnostics(scenes, stations, y_true, mu_raw, theta)
        uniq = pd.unique(scenes)
        s2r = {s: np.where(scenes == s)[0] for s in uniq}
        S = len(uniq)
        boots = {k: np.empty(n_boot) for k in RANK}
        for b in range(n_boot):
            idx = np.concatenate([s2r[uniq[i]] for i in rng.integers(0, S, S)])
            sc = _rank_metrics(scenes[idx], y_true[idx], mu_raw[idx], theta, alpha, cost)
            for k in RANK:
                boots[k][b] = sc[k]
        rec = {"model": base, "field": _is_field(base), "n_seeds": nsd, "n": len(y_true), "n_scenes": S}
        for k in RANK:
            rec[k] = round(pt[k], 4)
            lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
            rec[f"{k}_lo"], rec[f"{k}_hi"] = round(lo, 4), round(hi, 4)
        # r_struct = truth-anchored FIELD-structure, a co-primary field criterion (field>point)
        rec["r_struct"] = round(dg["r_struct"], 4) if np.isfinite(dg["r_struct"]) else np.nan
        for k in ("CCC", "CSI"):   # CCC = point-level fidelity (demoted); CSI = point detection
            rec[f"{k}_diag"] = round(dg[k], 4) if np.isfinite(dg[k]) else np.nan
        rows.append(rec)
        print(f"  {rec['model']:22s} [{nsd}sd] CRPS={rec['CRPS']:.3f} r_struct={rec['r_struct'] if rec['r_struct']==rec['r_struct'] else float('nan'):.2f} "
              f"Brier_c={rec['Brier_c']:.3f} PICP={rec['PICP']:.2f}", flush=True)
    if not rows:
        print(f"\n[ci_axes] no valid preds_*.csv under {OUT} — nothing to evaluate yet.")
        return
    # field models rank first (by CRPS); point-only predictors listed after, flagged field=0
    out = pd.DataFrame(rows).sort_values(["field", "CRPS"], ascending=[False, True])
    out.to_csv(OUT / "ci_axes.csv", index=False)
    nf = int(out["field"].sum())
    print(f"\nsaved {OUT/'ci_axes.csv'} ({nf} field models + {len(out)-nf} point-only; "
          f"rank=CRPS then Brier among field=1; theta={theta}, 1-alpha={1-alpha:.2f}, "
          f"miss-cost c={cost}; seed-averaged, n_boot={n_boot})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--theta", type=float, default=12.0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--cost", type=float, default=5.0, help="miss/false-alarm cost ratio for Brier_c")
    ap.add_argument("--seed", type=int, default=1)   # eval bootstrap seed
    a = ap.parse_args()
    main(a.n_boot, a.theta, a.alpha, a.cost, a.seed)
