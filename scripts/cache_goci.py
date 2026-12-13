"""
scripts/00b_cache_goci.py
One-time preprocessing: materialise GOCI (log_chl, valid_mask) for every scene
in split_index.csv into a memory-mapped numpy array so training has zero I/O cost.

Output (in data/):
  goci_cache.npy     float16  (N_scenes, 2, H_ORIG, W_ORIG)
                               ch0 = log1p(CHL mg/m³)  where valid, else 0
                               ch1 = valid pixel mask  (0/1)
  goci_scenes.json   dict:  scene_time_beijing → row index in goci_cache.npy

After running this script, SceneDataset will automatically use the cache.
Estimated disk usage: ~2.4 GB (float16, all 10 754 scenes across all splits).
Expected runtime: 5–15 min depending on disk speed.

Run from benchmarks/ root:
  python scripts/00b_cache_goci.py
"""
from __future__ import annotations
import os

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
from dataset.scene import H_ORIG, W_ORIG
import pandas as pd

DATA_ROOT  = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data"))
CACHE_PATH = DATA_ROOT / "goci_cache.npy"
SCENE_JSON = DATA_ROOT / "goci_scenes.json"

H, W = H_ORIG, W_ORIG


def _extract_channels(npz_path: str) -> np.ndarray:
    """Return float16 (2, H, W): [log1p_chl, valid_mask]."""
    d = np.load(npz_path)
    chl  = d["chl"].astype(np.float32)
    flag = d["flag"].astype(np.int16)
    valid = (chl > 0) & (flag < 8)
    chl_safe = np.where(valid, chl, 0.0)        # clip invalid to 0 to avoid log1p(nan)
    log_chl  = np.log1p(chl_safe).astype(np.float16)
    vmask    = valid.astype(np.float16)
    return np.stack([log_chl, vmask], axis=0)   # (2, H_ORIG, W_ORIG)


def main() -> None:
    df = pd.read_csv(DATA_ROOT / "split_index.csv")

    # Unique (scene_time, npz_path) pairs, order deterministic
    scene_df = (
        df[["scene_time_beijing", "scene_npz_path"]]
        .drop_duplicates("scene_time_beijing")
        .sort_values("scene_time_beijing")
        .reset_index(drop=True)
    )
    N = len(scene_df)
    print(f"Unique scenes to cache: {N:,}")
    print(f"Cache file size (float16): ~{N * 2 * H * W * 2 / 1e9:.2f} GB")

    # Allocate output array (initially on disk as mmap)
    cache = np.lib.format.open_memmap(
        CACHE_PATH, mode="w+", dtype=np.float16, shape=(N, 2, H, W)
    )

    scene_index: dict[str, int] = {}
    t0 = time.time()
    errors = 0

    # scene_npz_path in split_index is often non-portable (Windows absolute / stale relative from the
    # data provider). Resolve each NPZ by FILENAME in THIS lake's local scene_npz dir instead.
    local_npz = DATA_ROOT / "goci" / "full" / "scene_npz"
    for idx, row in scene_df.iterrows():
        scene = row["scene_time_beijing"]
        name  = str(row["scene_npz_path"]).replace("\\", "/").split("/")[-1]   # basename, any sep
        cand  = local_npz / name
        path  = str(cand) if cand.exists() else row["scene_npz_path"]
        try:
            cache[idx] = _extract_channels(path)
            scene_index[scene] = int(idx)
        except Exception as e:
            print(f"  [WARN] {scene}: {e}")
            cache[idx] = np.zeros((2, H, W), dtype=np.float16)
            scene_index[scene] = int(idx)
            errors += 1

        if (idx + 1) % 500 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (idx + 1) * (N - idx - 1)
            print(f"  {idx+1:5d}/{N}  ({100*(idx+1)/N:.1f}%)  "
                  f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

    cache.flush()
    elapsed = time.time() - t0

    with open(SCENE_JSON, "w") as f:
        json.dump(scene_index, f, separators=(",", ":"))

    sz_mb = CACHE_PATH.stat().st_size / 1e6
    print(f"\nDone in {elapsed:.0f}s  |  {N} scenes  |  {sz_mb:.0f} MB  |  {errors} errors")
    print(f"  {CACHE_PATH}")
    print(f"  {SCENE_JSON}")


if __name__ == "__main__":
    main()
