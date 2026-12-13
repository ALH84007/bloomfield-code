"""scripts/operating_point_v2.py — the risk-controlled bloom-decision operating point, reviewer-hardened.

Fixes the panel's operating-point concerns on a SINGLE base model (MMGN, per the one-model deliverable):
 * TEMPORAL split is the PRIMARY (deployment) number; ROLLING-ORIGIN temporal cuts give the deployment
   *distribution* (worst-case), not just a mean; random exchangeable splits are an idealized i.i.d. bound.
 * G1 (exceedance-miss control) is conformal RISK control of the bloom-conditional miss: declare exceedance
   if score s >= lambda, lambda = finite-sample (n+1) lower quantile of calibration-bloom scores at level
   alpha -> P(miss | true exceedance) <= alpha (marginal over the exceedance sub-population; cite RCPS /
   conformal risk control; conditional coverage is provably impossible, Barber 2021).
 * G2 is genuine split-conformal on absolute residuals |y-mu| (NOT a Gaussian z-interval): radius at the
   ceil((n+1)(1-alpha)) order statistic -> station-level coverage >= 1-alpha. (Renamed station-anchoring;
   it bounds the level at truth locations, not interior structure.)
 * OPERATING CHARACTERISTIC: sweep alpha -> realized (miss, false-alarm) curve, so the guarantee's PRICE is
   a curve, not a point; and a STATUS-QUO baseline (leave-one-out station-mean alarm, no satellite/model)
   is run through the identical machinery, so we can see whether the model's discrimination lowers the
   false-alarm cost at matched miss -- i.e. whether the guarantee does real work over a no-skill base.

Env: SCENE_OUT (lake), BASE=mmgn, BLOOM_THETA=12. Writes SCENE_OUT/operating_point.csv (ROC) + prints.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(os.environ["SCENE_OUT"]); BASE = os.environ.get("BASE", "mmgn")
THETA = float(os.environ.get("BLOOM_THETA", "12.0"))
ALPHAS = [0.05, 0.10, 0.20]
ROLL_CUTS = [0.4, 0.5, 0.6, 0.7, 0.8]                        # rolling-origin temporal calibration fractions
ROC_ALPHAS = np.round(np.arange(0.02, 0.51, 0.02), 3)


def emp_quantile_low(x, level):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n == 0:
        return -np.inf
    k = min(max(int(np.ceil((n + 1) * level)) - 1, 0), n - 1)
    return float(x[k])


def load(base):
    fn = next((OUT / f"preds_{base}{s}.csv" for s in ("_c3_s1", "_s1", "_c1_s1")
               if (OUT / f"preds_{base}{s}.csv").exists()), None)
    if fn is None:
        return None
    d = pd.read_csv(fn).dropna(subset=["chl_mg_m3", "y_pred"]).copy()
    d["scene_time_beijing"] = d["scene_time_beijing"].astype(str)
    d = d[d["scene_time_beijing"] < "20250101"]        # 2021-2024 window only
    # status-quo baseline score: leave-one-out mean of the OTHER stations' truth at the same scene
    g = d.groupby("scene_time_beijing")["chl_mg_m3"]
    d["s_stnmean"] = (g.transform("sum") - d["chl_mg_m3"]) / (g.transform("count") - 1).clip(lower=1)
    d["s_model"] = d["y_pred"]
    return d


def g1(cal, ev, score, a):
    cb = cal[cal.chl_mg_m3 >= THETA]; eb = ev[ev.chl_mg_m3 >= THETA]; enb = ev[ev.chl_mg_m3 < THETA]
    if len(cb) < 5 or len(eb) < 5:
        return np.nan, np.nan, np.nan
    lam = emp_quantile_low(cb[score].values, a)
    miss = float((eb[score].values < lam).mean())
    fa = float((enb[score].values >= lam).mean()) if len(enb) else np.nan
    return lam, miss, fa


def g2(cal, ev, a):
    rcal = np.abs(cal.y_pred.values - cal.chl_mg_m3.values)
    q = emp_quantile_low(rcal, 1 - a)
    rev = np.abs(ev.y_pred.values - ev.chl_mg_m3.values)
    return float((rev <= q).mean()) if len(rev) else np.nan


def temporal_cut(d, frac):
    sc = sorted(d.scene_time_beijing.unique()); cut = sc[int(len(sc) * frac)]
    return d[d.scene_time_beijing <= cut], d[d.scene_time_beijing > cut]


def random_cut(d, seed):
    sc = np.array(sorted(d.scene_time_beijing.unique())); np.random.default_rng(seed).shuffle(sc)
    calsc = set(sc[: len(sc) // 2]); m = d.scene_time_beijing.isin(calsc)
    return d[m], d[~m]


def main():
    lake = OUT.name; d = load(BASE)
    if d is None:
        print(f"[OP] no preds for {BASE} @ {lake}"); return
    print(f"\n===== operating point @ {lake}  base={BASE}  theta={THETA} =====")

    # ---- PRIMARY: single temporal split (deployment) ----
    cal, ev = temporal_cut(d, 0.5)
    print(f"  [PRIMARY temporal 50/50]  cal_bloom={int((cal.chl_mg_m3>=THETA).sum())} eval_bloom={int((ev.chl_mg_m3>=THETA).sum())}")
    print("   alpha | model miss/FA        | stn-mean miss/FA     | G2 cover")
    for a in ALPHAS:
        _, mm, mf = g1(cal, ev, "s_model", a)
        _, sm, sf = g1(cal, ev, "s_stnmean", a)
        cov = g2(cal, ev, a)
        okm = "OK" if (mm == mm and mm <= a + 0.02) else "!!"
        print(f"    {a:.2f} | {mm:.3f}/{mf:.3f} {okm}      | {sm:.3f}/{sf:.3f}       | {cov:.3f}")
    # naive uncalibrated
    eb = ev[ev.chl_mg_m3 >= THETA]; enb = ev[ev.chl_mg_m3 < THETA]
    print(f"   naive(mu>=theta): miss={float((eb.y_pred<THETA).mean()):.3f} FA={float((enb.y_pred>=THETA).mean()):.3f}")

    # ---- ROLLING-ORIGIN temporal distribution (deployment worst-case) ----
    print("  [ROLLING temporal cuts] realized miss @alpha=0.10 across origins:")
    for a in (0.10,):
        misses = []
        for f in ROLL_CUTS:
            c, e = temporal_cut(d, f); _, m, _ = g1(c, e, "s_model", a); misses.append(m)
        ms = np.array([x for x in misses if x == x])
        print(f"    alpha={a}: cuts={[round(x,3) for x in misses]}  worst={np.nanmax(ms):.3f} mean={np.nanmean(ms):.3f} "
              f"(frac cuts <= alpha: {np.mean(ms<=a+1e-9):.2f})")

    # ---- RANDOM exchangeable reference (idealized i.i.d. bound), 50 splits ----
    rm = {a: [] for a in ALPHAS}; rc = {a: [] for a in ALPHAS}
    for s in range(50):
        c, e = random_cut(d, s)
        for a in ALPHAS:
            _, m, _ = g1(c, e, "s_model", a); rm[a].append(m); rc[a].append(g2(c, e, a))
    print("  [RANDOM exchangeable, mean over 50 (idealized bound)] alpha: mean_miss / mean_cover")
    for a in ALPHAS:
        print(f"    {a:.2f}: {np.nanmean(rm[a]):.3f} / {np.nanmean(rc[a]):.3f}")

    # ---- OPERATING CHARACTERISTIC (ROC): temporal split, sweep alpha ----
    roc = []
    for a in ROC_ALPHAS:
        _, mm, mf = g1(cal, ev, "s_model", a)
        _, sm, sf = g1(cal, ev, "s_stnmean", a)
        roc.append(dict(lake=lake, alpha=a, model_miss=mm, model_fa=mf, stnmean_miss=sm, stnmean_fa=sf))
    pd.DataFrame(roc).to_csv(OUT / "operating_point.csv", index=False)
    print(f"  saved {OUT/'operating_point.csv'} (ROC: model vs status-quo station-mean)")


if __name__ == "__main__":
    main()
