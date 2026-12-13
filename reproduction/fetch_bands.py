"""fetch_bands.py -- fetch raw Rrs_680/709/745 + flag (S010 crop) and per-scene metadata for a scene list.

Stores bands_raw/<UTC>.npz (float32 bands with original -999 fill, uint32 flag, 239x316) and appends a
row to logs/fetch_<tag>.csv (scene, status, bytes, seconds, processing_start, slot_acquisition_time,
product_version). Formula-agnostic: MCI versions are computed later from these bands.
Resumable (skips existing npz), >=1 s spacing per worker, 120 s timeout, no retries within a pass.
Usage: python fetch_bands.py <scene_list.txt (UTC times)> <tag> [--cap-gb 5]
"""
import argparse
import csv
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import dap_get  # noqa: E402  (logged, capped DAP2 client already used for the feasibility tests)
from mci_config import BANDS_DIR, CROP, PRODUCT, ROOT  # noqa: E402

META_KEYS = ("processing_start", "slot_acquisition_time", "product_version")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_list"); ap.add_argument("tag"); ap.add_argument("--cap-gb", type=float, default=5.0)
    a = ap.parse_args()
    dap_get.LOG = ROOT / "logs" / "requests.log"
    dap_get.TOTAL = ROOT / "logs" / f"transfer_{a.tag}.txt"
    dap_get.TOTAL_CAP = int(a.cap_gb * 2**30)
    BANDS_DIR.mkdir(parents=True, exist_ok=True)
    scenes = [s.strip() for s in open(a.scene_list) if s.strip()]
    st = ROOT / "logs" / f"fetch_{a.tag}.csv"
    new = not st.exists()
    r0, r1, c0, c1 = CROP["row_min"], CROP["row_max"] - 1, CROP["col_min"], CROP["col_max"] - 1
    vars_ = [PRODUCT["variable_fmt"].format(wl=b) for b in PRODUCT["bands"]] + ["/geophysical_data/flag"]
    n = 0
    with open(st, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["utc", "status", "bytes", "seconds", *META_KEYS, "fetched_utc"])
        for utc in scenes:
            out = BANDS_DIR / f"{utc}.npz"
            if out.exists():
                continue
            d0 = utc[:8]
            path = (f"GOCI-II/{d0[:4]}/{d0[4:6]}/{d0[6:]}/L2/GK2_GC2_L2_{utc}/"
                    f"GK2B_GOCI2_L2_{utc}_LA_S010_AC.nc")
            t0, before = time.time(), dap_get._total()
            try:
                das = dap_get.fetch(dap_get.BASE + path + ".das", cap=1 << 20)
                meta = {k: "" for k in META_KEYS}
                if das is not None:
                    t = das.decode(errors="ignore")
                    for k in META_KEYS:
                        m = re.search(k + r' "([^"]*)"', t)
                        meta[k] = m.group(1) if m else ""
                d = dap_get.subset(path, vars_, r0, r1, c0, c1) if das is not None else None
            except RuntimeError as e:
                print(f"STOP: {e}", flush=True); break
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            nb, dt = dap_get._total() - before, time.time() - t0
            if d is None:
                w.writerow([utc, "FAILED_or_MISSING", nb, f"{dt:.1f}", *[meta.get(k, "") for k in META_KEYS], stamp])
            else:
                tmp = out.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **{f"Rrs_{b}": d[f"Rrs_{b}"].astype(np.float32) for b in PRODUCT["bands"]},
                                    flag=d["flag"].astype(np.uint32), **{k: meta.get(k, "") for k in META_KEYS})
                os.replace(tmp, out)
                w.writerow([utc, "OK", nb, f"{dt:.1f}", *[meta.get(k, "") for k in META_KEYS], stamp])
            fh.flush(); n += 1
            if n % 100 == 0:
                print(f"{stamp} {a.tag}: {n} this pass, {dap_get._total()/2**30:.2f} GB", flush=True)
    print(f"{a.tag} pass done: {n} requested", flush=True)


if __name__ == "__main__":
    main()
