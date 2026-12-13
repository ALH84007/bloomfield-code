"""
scripts/cache_olci.py -- build a date-indexed Sentinel-3 OLCI cache on the lake grid,
for use as the OLCI input channel in the redefined C2/C4 configs (scene.py).

OLCI is ~1 pass/day and cloud-gapped (median 29% lake coverage per scene). We merge all
same-day passes (per-pixel mean of valid retrievals) to maximise daily coverage, and
index by Beijing date. At a GOCI scene time (hourly), the OLCI channel is that day's
merged OLCI field (a daily field; the same across the day's GOCI slots).

Sentinel `time_start_utc` is UTC -> +8 h Beijing for the date key.
Outputs (mirrors goci_cache):
  data/olci_cache.npy    float16  (N_dates, 2, H_ORIG, W_ORIG)   ch0=chl(mg/m3), ch1=valid
  data/olci_dates.json   dict: 'YYYYMMDD' (Beijing) -> row index
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))   # so `dataset` resolves when run standalone

import numpy as np
from dataset.scene import H_ORIG, W_ORIG
import pandas as pd

DATA = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[1].parent / "data"))
# Processed OLCI grid dir (batch summary + scene_npz/*_lake_state.npz). Tai ships this under
# sentinel/tai_sentinel_grid; probe a couple of legacy locations too.
SEN = next((p for p in (DATA / "sentinel" / "tai_sentinel_grid",
                        DATA / "tai_sentinel" / "tai_sentinel_grid",
                        DATA / "sentinel")
            if (p / "scene_npz").is_dir()), None)


def main():
    # chao/hongze currently ship only RAW *.SEN3 products under sentinel/ (no processed scene_npz),
    # so there is nothing to cache yet -> skip cleanly. C3 then runs without OLCI; C1/C2 are unaffected.
    if SEN is None:
        print(f"[cache_olci] no processed OLCI grid (sentinel/tai_sentinel_grid/scene_npz) under {DATA}. "
              f"Skipping OLCI cache -> C3 runs GOCI-only for this lake; C1/C2 unaffected.")
        return
    npz_dir = SEN / "scene_npz"
    summ_csv = SEN / "batch_state_summary_tai_sentinel_grid.csv"
    if summ_csv.exists():                                   # tai: day from the batch summary
        summ = pd.read_csv(summ_csv).dropna(subset=["product_name", "time_start_utc"]).copy()
        summ["day"] = (pd.to_datetime(summ["time_start_utc"], format="%Y%m%dT%H%M%S")
                       + pd.Timedelta(hours=8)).dt.strftime("%Y%m%d")
    else:                                                   # chao/hongze: day from scene_npz filenames
        import re
        rows = []
        for fp in sorted(npz_dir.glob("*_lake_state.npz")):
            m = re.search(r"(\d{8}T\d{6})", fp.name)        # UTC start time in the S3 product name
            if not m:
                continue
            day = (pd.to_datetime(m.group(1), format="%Y%m%dT%H%M%S")
                   + pd.Timedelta(hours=8)).strftime("%Y%m%d")
            rows.append({"product_name": fp.name[:-len("_lake_state.npz")], "day": day})
        summ = pd.DataFrame(rows)
        print(f"[cache_olci] no batch summary; derived {len(summ)} scenes' days from filenames")
    # benchmark window: keep <= 2024 (2025-Q1 excluded by design; documented cutoff)
    summ = summ[summ["day"] <= "20241231"]

    days = sorted(summ["day"].unique())
    idx = {d: i for i, d in enumerate(days)}
    H, W = H_ORIG, W_ORIG
    cache = np.zeros((len(days), 2, H, W), dtype=np.float16)
    n_used = 0
    for d, g in summ.groupby("day"):
        acc = np.zeros((H, W)); cnt = np.zeros((H, W))
        for _, r in g.iterrows():
            fp = npz_dir / (r["product_name"] + "_lake_state.npz")
            if not fp.exists():
                continue
            z = np.load(fp)
            chl, obs = z["chl"], z["obs_mask"].astype(bool) & np.isfinite(z["chl"])
            acc[obs] += chl[obs]; cnt[obs] += 1
            n_used += 1
        valid = cnt > 0
        merged = np.zeros((H, W)); merged[valid] = acc[valid] / cnt[valid]
        cache[idx[d], 0] = merged.astype(np.float16)
        cache[idx[d], 1] = valid.astype(np.float16)

    np.save(DATA / "olci_cache.npy", cache)
    json.dump(idx, open(DATA / "olci_dates.json", "w"))
    lake = np.load(SEN / "lake_meta_taihu_grid.npz")["lake_mask"].astype(bool)
    daily_cov = [((cache[i, 1] > 0) & lake).sum() / lake.sum() for i in range(len(days))]
    print(f"[olci_cache] {len(days)} days (<=2024), scenes merged={n_used}")
    print(f"  daily lake coverage after same-day merge: median={np.median(daily_cov):.2f} "
          f"mean={np.mean(daily_cov):.2f}, days>50%={np.mean(np.array(daily_cov)>0.5):.2f}")
    print(f"  saved data/olci_cache.npy {cache.shape} + olci_dates.json")


if __name__ == "__main__":
    main()
