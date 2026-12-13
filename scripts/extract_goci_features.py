"""
scripts/extract_goci_features.py
Pre-compute GOCI satellite features at each station pixel from NPZ files.
Each NPZ is loaded once per scene; all stations in that scene are processed together.

Features extracted per (scene_time, station):
  goci_chl_pixel   — CHL mg/m³ at station pixel if flag==0, else NaN
  goci_flag_pixel  — raw flag value (0=strict-valid)
  goci_chl_local   — mean CHL of valid pixels in 5×5 patch (NaN if none)
  goci_frac_local  — fraction of valid pixels in 5×5 patch
  valid_ratio      — scene-level strict-valid / lake-pixel ratio

Output: data/goci_station_features.csv
Run from benchmarks/ root:
  python scripts/extract_goci_features.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data" / "tai"))
# per-lake GOCI scene summary (valid_ratio); defaults under the selected lake's data root
GOCI_IDX  = Path(os.environ.get("SCENE_GOCI_IDX", DATA_ROOT / "goci" / "full" / "batch_state_summary_full.csv"))
SPLIT_CSV = DATA_ROOT / "split_index.csv"
OUT_CSV   = DATA_ROOT / "goci_station_features.csv"

HALF = 2   # 5×5 patch: center ± 2


def extract_local(chl: np.ndarray, flag: np.ndarray, r: int, c: int):
    H, W = chl.shape
    r0, r1 = max(0, r - HALF), min(H, r + HALF + 1)
    c0, c1 = max(0, c - HALF), min(W, c + HALF + 1)
    patch_flag = flag[r0:r1, c0:c1]
    patch_chl  = chl[r0:r1, c0:c1]
    valid_mask = patch_flag == 0
    n_valid    = int(valid_mask.sum())
    n_total    = patch_flag.size
    frac_local = n_valid / n_total
    chl_local  = float(patch_chl[valid_mask].mean()) if n_valid > 0 else float("nan")
    return frac_local, chl_local


def main() -> None:
    split_df = pd.read_csv(SPLIT_CSV)

    # scene-level valid_ratio from the summary CSV (optional; NaN if the summary is absent)
    if GOCI_IDX.exists():
        goci_idx = pd.read_csv(GOCI_IDX)
        goci_idx["time_beijing"] = goci_idx["time_beijing"].astype(str)
        goci_idx["valid_ratio"] = (
            goci_idx["strict_valid_lake_pixels"] / goci_idx["lake_pixel_count"]
        )
        vr_map = goci_idx.set_index("time_beijing")["valid_ratio"].to_dict()
    else:
        print(f"[extract_goci] no scene summary at {GOCI_IDX}; valid_ratio -> NaN")
        vr_map = {}

    groups = list(split_df.groupby("scene_time_beijing", sort=False))
    total  = len(groups)
    records = []

    local_npz = DATA_ROOT / "goci" / "full" / "scene_npz"   # resolve non-portable paths by basename
    print(f"Processing {total:,} scenes ...")
    for i, (scene_time, grp) in enumerate(groups):
        if i % 1000 == 0:
            print(f"  {i:5d}/{total} ...")

        _name = str(grp["scene_npz_path"].iloc[0]).replace("\\", "/").split("/")[-1]
        _cand = local_npz / _name
        npz_path = str(_cand) if _cand.exists() else grp["scene_npz_path"].iloc[0]
        vr = vr_map.get(scene_time, float("nan"))

        try:
            data = np.load(npz_path)
            chl_arr  = data["chl"]   # (H_ORIG, W_ORIG) float32
            flag_arr = data["flag"]  # (H_ORIG, W_ORIG) uint8
        except Exception:
            for _, row in grp.iterrows():
                records.append({
                    "scene_time_beijing": scene_time,
                    "station_name":       row["station_name"],
                    "goci_chl_pixel":     float("nan"),
                    "goci_flag_pixel":    -1,
                    "goci_chl_local":     float("nan"),
                    "goci_frac_local":    0.0,
                    "valid_ratio":        vr,
                })
            continue

        for _, row in grp.iterrows():
            r, c = int(row["grid_row"]), int(row["grid_col"])
            px_flag = int(flag_arr[r, c])
            px_chl  = float(chl_arr[r, c]) if px_flag == 0 else float("nan")
            frac_local, chl_local = extract_local(chl_arr, flag_arr, r, c)
            records.append({
                "scene_time_beijing": scene_time,
                "station_name":       row["station_name"],
                "goci_chl_pixel":     px_chl,
                "goci_flag_pixel":    px_flag,
                "goci_chl_local":     chl_local,
                "goci_frac_local":    frac_local,
                "valid_ratio":        vr,
            })

    out = pd.DataFrame(records)
    out.to_csv(OUT_CSV, index=False)

    n_valid_pixel = out["goci_chl_pixel"].notna().sum()
    print(f"\nDone. {len(out):,} rows saved → {OUT_CSV}")
    print(f"  pixel strict-valid : {n_valid_pixel:,} ({100*n_valid_pixel/len(out):.1f}%)")
    print(f"  local patch valid  : {(out['goci_frac_local']>0).sum():,} ({100*(out['goci_frac_local']>0).mean():.1f}%)")
    print(f"\nSample:\n{out.head(3).to_string()}")


if __name__ == "__main__":
    main()
