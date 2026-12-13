"""
scripts/da_baseline.py -- Run the official-DAPPER EnKF field-assimilation baseline.
Tests whether a genuine forecast+update data-assimilation model (persistence forecast +
official DAPPER `EnKF_analysis` over the other stations, leave-one-station-out, no
self-history) beats the static spatial reconstructor (IGNNK CCC 0.441). See
models/dapper_da.py for the assimilation set-up (analysis update = official DAPPER).
Run:  python scripts/da_baseline.py [taihu|chao|hongze]
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from models.dapper_da import fit_and_run, DATA

OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
# lake registry -- Chaohu/Hongze plug in here (split already present; IGNNK ref filled
# once their model-level benchmark runs).
LAKE_SPLIT = {"tai": DATA / "tai" / "split_index.csv",
              "chao": DATA / "chao" / "split_index.csv",
              "hongze": DATA / "hongze" / "split_index.csv"}
LAKE_IGNNK = {"tai": 0.441, "chao": None, "hongze": None}


def main():
    if len(sys.argv) > 1:                       # explicit lake overrides
        lake = sys.argv[1]; sp = LAKE_SPLIT[lake]
    else:                                       # no argv (orchestrator): follow the env-selected
        from dataset.scene import _DATA_ROOT    # lake (SCENE_DATA_ROOT) like every other model
        sp = _DATA_ROOT / "split_index.csv"
        lake = _DATA_ROOT.name           # data/<lake> layout -> tai / chao / hongze
    if not sp.exists():
        print(f"[{lake}] split_index missing at {sp}"); return
    r = fit_and_run(sp, ignnk_ref=LAKE_IGNNK.get(lake))
    print(f"\n=== DAPPER ETKF field-assimilation baseline [{lake}] (log1p CCC) ===")
    print(f"best: L={r['L']} km, R_obs={r['R_obs']}, gamma={r['gamma']}")
    print(f"  ETKF DA (persistence forecast + ETKF update)  CCC_test = {r['CCC_test']}  (n={r['n_test']})")
    print(f"  ETKF, gamma=0 (no temporal propagation)       CCC_test = {r['CCC_no_temporal']}")
    print(f"  climatology (self-history reference)          CCC_test = {r['CCC_clim_selfhist']}")
    print(f"  [reference] IGNNK static spatial (no-self)    CCC      = {r['IGNNK_ref']}")
    print("\nReading: if DA (gamma>0) does not exceed the static spatial reconstructor,")
    print("temporal field propagation adds nothing here -- DA collapses to spatial")
    print("interpolation, because the missing magnitude lives at the held-out pixel, not")
    print("in the past of the other stations.")
    preds_df = r.pop("preds_df")
    preds_df.to_csv(OUT / "preds_da.csv", index=False)    # standard preds -> uniform eval (ci_axes)
    pd.DataFrame([{**r, "lake": lake}]).to_csv(OUT / f"da_baseline_{lake}.csv", index=False)
    print(f"\nsaved outputs/preds_da.csv ({len(preds_df)} rows) + outputs/da_baseline_{lake}.csv")


if __name__ == "__main__":
    main()
