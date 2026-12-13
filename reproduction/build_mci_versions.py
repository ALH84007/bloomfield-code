"""build_mci_versions.py -- compute MCI rasters for every formula version from bands_raw/*.npz.

Output per version: mci_<version>/GK2B_GOCI2_L2_<UTC>_LA_S010_AC_MCI.npy, float32 (3,239,316)
[lon, lat, MCI], NaN invalid -- the legacy file layout -- plus mci_<version>/FORMULA_VERSION.json and a
per-scene manifest (valid px, out-of-valid-range px, processing_start). Validity is the legacy rule
(mci_config.valid: fill, static water mask); no flags, no valid-range clip.
The 28/72 version regenerated here is checked against the legacy files in validate_formula.py.
Usage: python build_mci_versions.py [--versions goci2_corrected_29_65 meris_coefficient_28_72]
"""
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from _paths import INPUTS
from mci_config import BANDS_DIR, PRODUCT, ROOT, VERSIONS, WATER_MASK, in_valid_range, mci, valid

CROP_DIR = str(INPUTS / "mci/crop_para")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS))
    a = ap.parse_args()
    lat, lon = np.load(f"{CROP_DIR}/lat_crop.npy"), np.load(f"{CROP_DIR}/lon_crop.npy")
    water = np.load(WATER_MASK)
    files = sorted(BANDS_DIR.glob("*.npz"))
    rows = []
    outs = {v: ROOT / f"mci_{v}" for v in a.versions}
    for v, d in outs.items():
        d.mkdir(parents=True, exist_ok=True)
        json.dump(dict(version=v, alpha=str(VERSIONS[v]["alpha"]), alpha_float=float(VERSIONS[v]["alpha"]),
                       wavelengths_nm=VERSIONS[v]["wl"], note=VERSIONS[v]["note"],
                       formula="MCI = Rrs709 - Rrs680 - alpha*(Rrs745 - Rrs680)", reflectance="Rrs (sr^-1)",
                       product=PRODUCT, validity="fill(-999) in any band OR outside static water mask -> NaN; no flags; "
                       "no valid-range clip (legacy rule)", water_mask=str(WATER_MASK),
                       built_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")),
                  open(d / "FORMULA_VERSION.json", "w"), indent=1)
    for f in files:
        b = np.load(f)
        r6, r7, r4 = (b[f"Rrs_{w}"].astype(np.float64) for w in PRODUCT["bands"])
        ok = valid(r6, r7, r4, water)
        oor = ok & ~in_valid_range(r6, r7, r4)     # diagnostic only: valid MCI pixels outside [-0.01, 0.1]
        for v, d in outs.items():
            m = np.where(ok, mci(r6, r7, r4, v), np.nan)
            np.save(d / f"GK2B_GOCI2_L2_{f.stem}_LA_S010_AC_MCI.npy", np.stack([lon, lat, m]).astype(np.float32))
        rows.append(dict(utc=f.stem, valid_px=int(ok.sum()), out_of_valid_range_px=int(oor.sum()),
                         processing_start=str(b["processing_start"]), slot_acquisition_time=str(b["slot_acquisition_time"]),
                         product_version=str(b["product_version"])))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "manifests" / "mci_build_manifest.csv", index=False)
    print(f"built {len(df)} scenes x {list(outs)}; scenes with valid px: {(df.valid_px > 0).sum()}; "
          f"out-of-valid-range px total: {df.out_of_valid_range_px.sum()} of {df.valid_px.sum()}")


if __name__ == "__main__":
    main()
