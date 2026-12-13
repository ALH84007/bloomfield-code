"""scripts/aci_op.py — Adaptive Conformal Inference (Gibbs & Candes 2021) to restore bloom-miss control
under the temporal distribution shift that breaks split-conformal on Hongze.

Split-conformal fixes lambda from a calibration set and guarantees the miss rate ONLY under exchangeability;
Hongze's bloom regime drifts across the temporal split, so the fixed lambda undercovers (miss >> alpha).
ACI processes the deployment stream in time order and feedback-controls the miss rate: it keeps an adaptive
level a_t, sets lambda_t = level-a_t lower quantile of calibration-bloom scores, and after each TRUE bloom
updates a_t <- clip(a_t + gamma (alpha - miss_t)). Gibbs-Candes: the realized long-run miss rate -> alpha for
ANY sequence, no exchangeability needed. We compare fixed-lambda split-conformal vs ACI on the temporal
eval stream for each lake. Env: SCENE_OUT, BASE=mmgn, BLOOM_THETA=12, ACI_GAMMA.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np, pandas as pd

OUT = Path(os.environ["SCENE_OUT"]); BASE = os.environ.get("BASE", "mmgn")
THETA = float(os.environ.get("BLOOM_THETA", "12.0")); GAMMA = float(os.environ.get("ACI_GAMMA", "0.05"))
ALPHA = float(os.environ.get("ACI_ALPHA", "0.10"))


def emp_quantile_low(x, level):
    x = np.sort(np.asarray(x, float)); n = len(x)
    if n == 0:
        return -np.inf
    level = min(max(level, 0.0), 1.0)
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
    return d.sort_values("scene_time_beijing").reset_index(drop=True)


def main():
    lake = OUT.name; d = load(BASE)
    if d is None:
        print(f"[ACI] no preds @ {lake}"); return
    scenes = sorted(d.scene_time_beijing.unique()); cut = scenes[len(scenes) // 2]
    cal = d[d.scene_time_beijing <= cut]; ev = d[d.scene_time_beijing > cut].sort_values("scene_time_beijing")
    cb = np.sort(cal.loc[cal.chl_mg_m3 >= THETA, "y_pred"].values)     # calibration bloom scores
    if len(cb) < 20 or (ev.chl_mg_m3 >= THETA).sum() < 20:
        print(f"[ACI] {lake}: too few blooms"); return

    # ---- fixed-lambda split-conformal (baseline) ----
    lam0 = emp_quantile_low(cb, ALPHA)
    eb = ev[ev.chl_mg_m3 >= THETA]; enb = ev[ev.chl_mg_m3 < THETA]
    fx_miss = float((eb.y_pred.values < lam0).mean()); fx_fa = float((enb.y_pred.values >= lam0).mean())

    def run_aci(growing: bool):
        """ACI on the temporal stream. growing=True lets the quantile POOL adapt to the shift
        (append each revealed true-bloom score), else the pool is the fixed calibration set."""
        pool = list(cb); a_t = ALPHA; miss_stream = []; nb_alerts = 0; nb_tot = 0; a_hist = []
        for _, r in ev.iterrows():
            lam = emp_quantile_low(np.array(pool), a_t)
            alert = r.y_pred >= lam
            if r.chl_mg_m3 >= THETA:
                m = int(not alert); miss_stream.append(m)
                a_t = min(max(a_t + GAMMA * (ALPHA - m), 0.0), 1.0); a_hist.append(a_t)
                if growing:
                    pool.append(r.y_pred)                       # online: pool tracks the shifted regime
            else:
                nb_tot += 1; nb_alerts += int(alert)
        return float(np.mean(miss_stream)), nb_alerts / max(nb_tot, 1), a_t, float(np.mean(a_hist))

    print(f"[{lake}] theta={THETA} alpha={ALPHA} gamma={GAMMA}  (eval blooms={len(eb)})")
    print(f"   fixed split-conformal      : miss={fx_miss:.3f} {'OK' if fx_miss<=ALPHA+0.02 else 'BREAK'}   FA={fx_fa:.3f}")
    for label, grow in (("ACI (fixed pool)", False), ("ACI (growing pool)", True)):
        m, fa, af, am = run_aci(grow)
        print(f"   {label:26s}: miss={m:.3f} {'OK' if m<=ALPHA+0.02 else 'BREAK'}   FA={fa:.3f}   a_t final={af:.3f} mean={am:.3f}")


if __name__ == "__main__":
    main()
