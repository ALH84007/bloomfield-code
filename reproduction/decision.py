"""decision.py -- P3 bloom-decision comparison, strictly forward-only (internal analysis).

For each lake and model (seed-mean predictions on the test rows < 2025):
  split the test stream at a time cut (primary 0.5, rolling 0.4..0.8): CALIBRATION = scenes <= cut (past),
  EVALUATION = scenes > cut (future). Nothing from the evaluation half is used to calibrate.
  * Forward predictive scale: sigma = std of log1p residuals on the calibration half only.
  * BSS on the evaluation half: p = 1 - Phi((log1p 12 - log1p mu)/sigma), reference = per-station
    TRAINING-window bloom rate (as the paper).
  * Fixed conformal (G1): lambda = finite-sample (n+1) lower alpha-quantile of calibration bloom scores
    (score = mu); report miss | bloom, false-alarm rate | no bloom, precision, alert frequency.
  * Adaptive conformal (ACI, Gibbs & Candes, gamma = 0.05 as the paper's aci_op.py): processed in time order.
  * Relative economic value V(C/L) on the evaluation half from the forward p (Murphy/Richardson).
  * Descriptive operating characteristic: false-alarm rate at the threshold giving 10% miss on the evaluation
    half (uses evaluation labels -> NOT a deployable rule; for model comparison only).
Station-only references: per-station training climatology; station-mean alert (score = mean of the OTHER
stations' current readings in the scene, i.e. observed context only).
"""
from __future__ import annotations
import argparse, glob, json, re
from pathlib import Path
from _paths import INPUTS

import numpy as np, pandas as pd
from scipy.stats import norm

THETA, ALPHA, GAMMA = 12.0, 0.10, 0.05
CUTS = [0.4, 0.5, 0.6, 0.7, 0.8]
RATIOS = np.round(np.arange(0.02, 0.801, 0.01), 2)


def qlow(x, level):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n == 0: return -np.inf
    k = min(max(int(np.ceil((n + 1) * min(max(level, 0), 1))) - 1, 0), n - 1)
    return float(x[k])


def load(path_glob):
    w = None
    for i, f in enumerate(sorted(glob.glob(path_glob))):
        d = pd.read_csv(f).dropna(subset=["chl_mg_m3", "y_pred"]); d["scene_time_beijing"] = d.scene_time_beijing.astype(str)
        d = d[d.scene_time_beijing < "20250101"].drop_duplicates(["scene_time_beijing", "station_name"]).rename(columns={"y_pred": f"p{i}"})
        w = d[["scene_time_beijing", "station_name", "chl_mg_m3", f"p{i}"]] if w is None else w.merge(d[["scene_time_beijing", "station_name", f"p{i}"]], on=["scene_time_beijing", "station_name"])
    if w is None: return None
    pc = [c for c in w if re.fullmatch(r"p\d+", c)]
    w["mu"] = np.clip(w[pc].mean(1), 0, 229); w["n_seeds"] = len(pc)
    return w[["scene_time_beijing", "station_name", "chl_mg_m3", "mu", "n_seeds"]]


def evaluate(d, rate_by_stn, rate_glob, cut_frac):
    d = d.sort_values("scene_time_beijing").reset_index(drop=True)
    sc = sorted(d.scene_time_beijing.unique()); cut = sc[int(len(sc) * cut_frac)]
    cal, ev = d[d.scene_time_beijing <= cut], d[d.scene_time_beijing > cut]
    e_cal, e_ev = cal.chl_mg_m3 >= THETA, (ev.chl_mg_m3 >= THETA).to_numpy()
    out = dict(cut=cut_frac, n_cal=len(cal), n_eval=len(ev), eval_bloom_rate=float(e_ev.mean()), cal_bloom_rate=float(e_cal.mean()))
    # fixed conformal
    lam = qlow(cal.mu[e_cal], ALPHA); alert = ev.mu.to_numpy() >= lam
    out.update(fixed_miss=float((~alert[e_ev]).mean()), fixed_fa=float(alert[~e_ev].mean()),
               fixed_precision=float(e_ev[alert].mean()) if alert.any() else np.nan, fixed_alert_freq=float(alert.mean()))
    if cut_frac != 0.5:
        return out
    # forward sigma, BSS, economic value
    sig = float(np.std(np.log1p(cal.mu) - np.log1p(cal.chl_mg_m3)))
    p = 1 - norm.cdf((np.log1p(THETA) - np.log1p(ev.mu.to_numpy())) / max(sig, 1e-6))
    pref = np.array([rate_by_stn.get(s, rate_glob) for s in ev.station_name])
    bs, bsr = np.mean((p - e_ev) ** 2), np.mean((pref - e_ev) ** 2)
    out.update(sigma_forward=sig, BS=bs, BS_ref=bsr, BSS=1 - bs / bsr)
    base = e_ev.mean(); V = []
    for r in RATIOS:
        act = p >= r
        e_f = r * act.mean() + (~act & e_ev).mean()            # cost units: C per action, L=1 per missed event
        e_c = min(r, base); e_p = r * base
        V.append((e_c - e_f) / (e_c - e_p) if e_c > e_p else np.nan)
    V = np.array(V)
    out.update(V_peak=float(np.nanmax(V)), V_peak_ratio=float(RATIOS[np.nanargmax(V)]),
               V_pos_ratios=f"{RATIOS[V > 0].min():.2f}-{RATIOS[V > 0].max():.2f}" if (V > 0).any() else "none", V_pos_n=int((V > 0).sum()))
    # ACI on the evaluation stream (pool grows with revealed bloom scores, as aci_op.py)
    pool = list(np.sort(cal.mu[e_cal])); a_t = ALPHA; al, ms = [], []
    for mu_i, y_i in zip(ev.mu.to_numpy(), e_ev):
        lam_t = qlow(pool, a_t); a = mu_i >= lam_t; al.append(a)
        if y_i:
            m = float(not a); ms.append(m); a_t = min(max(a_t + GAMMA * (ALPHA - m), 0.0), 1.0); pool.append(mu_i)
    al = np.array(al)
    out.update(aci_miss=float(np.mean(ms)) if ms else np.nan, aci_fa=float(al[~e_ev].mean()),
               aci_precision=float(e_ev[al].mean()) if al.any() else np.nan, aci_alert_freq=float(al.mean()))
    # descriptive OC: FA at 10% miss on the evaluation half
    thr = np.quantile(ev.mu.to_numpy()[e_ev], 0.10)
    out["oc_fa_at_miss10"] = float((ev.mu.to_numpy()[~e_ev] >= thr).mean())
    out["_V_curve"] = V.tolist()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True, help="json: {lake: {model: glob}}")
    ap.add_argument("--data", required=True); ap.add_argument("--result", required=True)
    ap.add_argument("--inputs", type=Path, default=INPUTS, help="base for portable prediction paths")
    a = ap.parse_args(); spec = json.load(open(a.spec)); res = Path(a.result); res.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for lake, models in spec.items():
        sp = pd.read_csv(Path(a.data) / lake / "split_index.csv"); sp["y"] = sp.chl_value * 1000
        tr = sp[sp.split == "train"]
        clim = tr.groupby("station_name").y.mean().to_dict()
        rate = tr.assign(e=tr.y >= THETA).groupby("station_name").e.mean().to_dict(); rg = float((tr.y >= THETA).mean())
        ref = None
        for name, g in models.items():
            d = load(str(a.inputs / g))
            if d is None: print(f"[{lake}] {name}: no preds"); continue
            ref = d if ref is None else ref
            for cf in CUTS:
                r = evaluate(d, rate, rg, cf); V = r.pop("_V_curve", None)
                rows.append(dict(lake=lake, model=name, n_seeds=int(d.n_seeds.iloc[0]), **r))
                if V is not None: curves += [dict(lake=lake, model=name, ratio=x, V=v) for x, v in zip(RATIOS, V)]
        # station-only references on the SAME rows as the first model
        base = ref[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
        cl = base.assign(mu=base.station_name.map(clim), n_seeds=1)
        g = base.groupby("scene_time_beijing").chl_mg_m3
        sm = base.assign(mu=((g.transform("sum") - base.chl_mg_m3) / (g.transform("count") - 1)).where(g.transform("count") > 1), n_seeds=1).dropna(subset=["mu"])
        for name, d in (("station_climatology", cl), ("station_mean_alert", sm)):
            for cf in CUTS:
                r = evaluate(d, rate, rg, cf); V = r.pop("_V_curve", None)
                rows.append(dict(lake=lake, model=name, n_seeds=1, **r))
                if V is not None: curves += [dict(lake=lake, model=name, ratio=x, V=v) for x, v in zip(RATIOS, V)]
    df = pd.DataFrame(rows); df.to_csv(res / "P3_decision_results_all_cuts.csv", index=False)
    df[df.cut == 0.5].to_csv(res / "P3_decision_results.csv", index=False)
    pd.DataFrame(curves).to_csv(res / "P3_value_curves.csv", index=False)
    roll = df.groupby(["lake", "model"]).fixed_miss.agg(["mean", "max"]).rename(columns={"mean": "roll_miss_mean", "max": "roll_miss_worst"})
    print(df[df.cut == 0.5].merge(roll, on=["lake", "model"])[["lake", "model", "BSS", "fixed_miss", "fixed_fa", "fixed_precision", "aci_miss", "aci_fa",
                                                              "oc_fa_at_miss10", "V_peak", "V_pos_ratios", "roll_miss_worst"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
