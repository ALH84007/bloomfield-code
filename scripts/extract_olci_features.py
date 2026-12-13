"""
scripts/extract_olci_features.py
Pre-compute OLCI (Sentinel-3) satellite features at each station pixel.

OLCI is a DAILY product (unlike per-scene GOCI): it is keyed by the Beijing date
(scene_time_beijing[:8]) via the date-indexed olci_cache.npy + olci_dates.json.
For each (scene, station) we sample the day's OLCI field at the station pixel.

Output column (consumed by models/ggnet.py C3): olci_chl_pixel  — OLCI CHL mg/m^3
at the station pixel if that pixel is valid that day, else NaN.

Lake-agnostic via SCENE_DATA_ROOT. Run from benchmarks/ root:
  python scripts/extract_olci_features.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data" / "tai"))
SPLIT_CSV = DATA_ROOT / "split_index.csv"
OLCI_NPY  = DATA_ROOT / "olci_cache.npy"     # (N_days, 2, H, W): ch0 raw mg/m3, ch1 valid
OLCI_JSON = DATA_ROOT / "olci_dates.json"    # 'YYYYMMDD' (Beijing day) -> row
OUT_CSV   = DATA_ROOT / "olci_station_features.csv"


def main() -> None:
    split_df = pd.read_csv(SPLIT_CSV)
    if not (OLCI_NPY.exists() and OLCI_JSON.exists()):
        # No OLCI cache -> emit an all-NaN table so C3 fusion GNNs still load (OLCI = missing).
        print(f"[extract_olci] no OLCI cache at {OLCI_NPY}; writing all-NaN {OUT_CSV.name}")
        out = split_df[["scene_time_beijing", "station_name"]].copy()
        out["olci_chl_pixel"] = np.nan
        out.to_csv(OUT_CSV, index=False)
        return

    olci = np.load(OLCI_NPY, mmap_mode="r")
    with open(OLCI_JSON) as f:
        oidx = json.load(f)

    records = []
    groups = list(split_df.groupby("scene_time_beijing", sort=False))
    print(f"Processing {len(groups):,} scenes ...")
    for i, (scene_time, grp) in enumerate(groups):
        if i % 1000 == 0:
            print(f"  {i:5d}/{len(groups)} ...")
        day = str(scene_time)[:8]
        k = oidx.get(day)
        field = olci[k].astype(np.float32) if k is not None else None   # (2, H, W)
        for _, row in grp.iterrows():
            r, c = int(row["grid_row"]), int(row["grid_col"])
            if field is not None and field[1, r, c] > 0:
                val = float(field[0, r, c])          # raw mg/m3 where valid
            else:
                val = float("nan")
            records.append({"scene_time_beijing": scene_time,
                            "station_name": row["station_name"],
                            "olci_chl_pixel": val})

    out = pd.DataFrame(records)
    out.to_csv(OUT_CSV, index=False)
    n_valid = out["olci_chl_pixel"].notna().sum()
    print(f"\nDone. {len(out):,} rows -> {OUT_CSV}")
    print(f"  OLCI-valid at station pixel: {n_valid:,} ({100*n_valid/max(len(out),1):.1f}%)")


if __name__ == "__main__":
    main()
