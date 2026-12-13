"""scripts/option1_mmgn_crg.py — POST-HOC CRG reliability gate on mmgn (NO training, light CPU).

Gate mmgn's satellite version (c3) vs its station-only version (c1) per scene by a NON-circular
GOCI reliability r(scene) (valid coverage x spatial signal). Split-conformal: pick the threshold on a
calibration half, apply on the eval half. Tests whether "trust the satellite only when reliable, else
fall back to stations" beats always-c3. Value axis only here (fields gated the same way for structure).
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1]))
from dataset.scene import _apply_goci_norm, _CACHE_NPY, _CACHE_JSON

DATA = Path(os.environ["SCENE_DATA_ROOT"]); OUT = Path(os.environ["SCENE_OUT"]); META = os.environ["SCENE_META"]
mask = np.load(META)["lake_mask"].astype(bool); rows, cols = np.where(mask)
g = np.load(_CACHE_NPY, mmap_mode="r"); gidx = json.load(open(_CACHE_JSON))


def reliability(scene):
    """NON-circular satellite reliability: valid coverage x spatial signal (std of goci_norm over lake)."""
    if scene not in gidx:
        return 0.0
    gn = _apply_goci_norm(g[gidx[scene]].astype(np.float32))
    S = gn[0][rows, cols]; V = gn[1][rows, cols] > 0
    cov = V.mean()
    sig = np.std(np.clip(S[V], -3, 3)) if V.sum() > 50 else 0.0     # low std = near-uniform = weak structure
    return float(cov * min(sig, 2.0))


def load(cfg):
    d = pd.read_csv(OUT / f"preds_mmgn_{cfg}_s1.csv")
    return d.set_index(["scene_time_beijing", "station_name"])[["chl_mg_m3", "y_pred"]]


def main():
    c1, c3 = load("c1"), load("c3")
    m = c1.join(c3, lsuffix="_c1", rsuffix="_c3", how="inner").reset_index()
    scenes = sorted(m.scene_time_beijing.unique())
    r = {s: reliability(str(s)) for s in scenes}
    m["r"] = m.scene_time_beijing.map(r)
    # split-conformal: calibration = first half of scenes, eval = second half
    cal_sc = set(scenes[::2]); ev = m[~m.scene_time_beijing.isin(cal_sc)].copy(); cal = m[m.scene_time_beijing.isin(cal_sc)].copy()

    def mae(sel_pred, dd):
        return float(np.mean(np.abs(dd[sel_pred].values - dd.chl_mg_m3_c1.values)))

    # pick threshold lam on calibration: use c3 where r>=lam else c1, minimize cal MAE
    best_lam, best = None, 1e9
    for lam in np.quantile(cal.r, np.linspace(0, 1, 21)):
        gp = np.where(cal.r.values >= lam, cal.y_pred_c3.values, cal.y_pred_c1.values)
        e = float(np.mean(np.abs(gp - cal.chl_mg_m3_c1.values)))
        if e < best:
            best, best_lam = e, lam
    gp = np.where(ev.r.values >= best_lam, ev.y_pred_c3.values, ev.y_pred_c1.values)
    def _mae(p): return float(np.mean(np.abs(p - ev.chl_mg_m3_c1.values)))
    def _ccc(p):
        t = ev.chl_mg_m3_c1.values; cov = np.mean((p-p.mean())*(t-t.mean()))
        return 2*cov/(p.var()+t.var()+(p.mean()-t.mean())**2+1e-9)
    frac_c3 = float((ev.r.values >= best_lam).mean())
    print(f"[opt1-CRG] lam*={best_lam:.3f}  eval scenes uses-c3 frac={frac_c3:.2f}", flush=True)
    print(f"  always-c1 : MAE={_mae(ev.y_pred_c1.values):.2f}  CCC={_ccc(ev.y_pred_c1.values):.3f}", flush=True)
    print(f"  always-c3 : MAE={_mae(ev.y_pred_c3.values):.2f}  CCC={_ccc(ev.y_pred_c3.values):.3f}", flush=True)
    print(f"  CRG gate  : MAE={_mae(gp):.2f}  CCC={_ccc(gp):.3f}   <-- gated", flush=True)


if __name__ == "__main__":
    main()
