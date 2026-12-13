"""build_input_cache.py -- drop-in C2 satellite cache with corrected MCI (29/65) for Lake Tai.

experiment/data_mci_29_65/tai/ = symlinks to every entry of lake_benchmark_transfer/data/tai except
goci_cache.npy / goci_scenes.json, replaced by MCI in the same layout and rows (N, 2, 215, 272) float32.

Normalisation (tracked change, see NORMALISATION.md):
  Models read the cache only through dataset.scene._apply_goci_norm:  x = expm1(ch0);
  z = (x - mean_valid) / max(std_valid, 0.1);  0 where invalid.  The 0.1 floor is in CHL units (mg/m3).
  We store ch0 = log1p(K*(MCI - min_scene) + 1) with K = 1000, so x = K*MCI + c_scene and
  z = (MCI - mean) / max(std(MCI), 0.1/K) = per-scene z-score of MCI with a 1e-4 sr^-1 floor.
  Same conceptual protocol (per-scene, valid-pixel statistics only, no cross-scene / future statistics);
  only the numerical floor is expressed in MCI units instead of CHL units.
Sources: mci_goci2_corrected_29_65/ only (FORMULA_VERSION.json is checked). Missing scene -> valid = 0.
"""
import json
import os
from pathlib import Path
from _paths import INPUTS, RUNS

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

R = INPUTS
SRC = INPUTS / "data/submitted/tai"
X = RUNS / "mci"
MCI_DIR = X / "mci_goci2_corrected_29_65"
DST = X / "experiment/data_mci_29_65/tai"
K = 1000.0
R0, C0, H, W = 12, 22, 215, 272


def main():
    ver = json.load(open(MCI_DIR / "FORMULA_VERSION.json"))
    assert ver["version"] == "goci2_corrected_29_65" and ver["alpha"] == "29/65", ver
    DST.mkdir(parents=True, exist_ok=True)
    for p in SRC.iterdir():
        if p.name not in ("goci_cache.npy", "goci_scenes.json") and not (DST / p.name).exists():
            os.symlink(p, DST / p.name)
    idx = json.load(open(SRC / "goci_scenes.json"))
    out = open_memmap(DST / "goci_cache.npy.tmp", mode="w+", dtype=np.float32, shape=(len(idx), 2, H, W))
    rows = []
    for scene, j in idx.items():
        utc = (pd.Timestamp(scene[:8] + scene[9:]) - pd.Timedelta(hours=8)).strftime("%Y%m%d_%H%M%S")
        f = MCI_DIR / f"GK2B_GOCI2_L2_{utc}_LA_S010_AC_MCI.npy"
        out[j] = 0.0
        nv = 0
        if f.exists():
            m = np.load(f)[2][R0:R0 + H, C0:C0 + W].astype(np.float64)
            v = np.isfinite(m)
            if v.any():
                y = K * (m - np.nanmin(m)) + 1.0
                out[j, 0] = np.where(v, np.log1p(np.where(v, y, 0.0)), 0.0)
                out[j, 1] = v
                nv = int(v.sum())
        rows.append(dict(scene_time_beijing=scene, utc=utc, mci_file=f.exists(), mci_valid_px=nv))
    out.flush(); del out
    os.replace(DST / "goci_cache.npy.tmp", DST / "goci_cache.npy")
    json.dump(idx, open(DST / "goci_scenes.json", "w"))
    json.dump(dict(formula=ver, encoding=f"ch0=log1p({K:g}*(MCI-min_scene)+1), ch1=valid",
                   effective_sigma_floor_sr_inv=0.1 / K), open(DST / "CACHE_VERSION.json", "w"), indent=1)
    df = pd.DataFrame(rows); df.to_csv(X / "experiment/input_cache_manifest.csv", index=False)
    df["year"] = df.scene_time_beijing.str[:4]
    print(df.assign(ne=df.mci_valid_px > 0).groupby("year").agg(scenes=("ne", "size"), files=("mci_file", "sum"),
                                                                 nonempty=("ne", "sum")))


if __name__ == "__main__":
    main()
