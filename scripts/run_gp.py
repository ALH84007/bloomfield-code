"""
scripts/run_gp.py
Gaussian Process C1 and Regression Kriging C3 spatial models.

GP C1
-----
Fits a spatial RBF Gaussian Process (sklearn) in log1p(CHL) space to 8 context
stations (LOO) per test scene.  Outputs predictive (μ, σ) at the target station.
CRPS and Cov90 are computed from the Gaussian predictive distribution.

Regression Kriging C3
---------------------
Fits a linear trend CHL_log ~ GOCI_log at context stations (using goci_station_
features.csv), then applies Ordinary Kriging on the residuals.  Analogous to
Universal Kriging with GOCI as the external drift variable.

Run from benchmarks/ root:
  python scripts/run_gp.py          # GP C1 + Reg. Kriging C3
  python scripts/run_gp.py --gp-only
"""
from __future__ import annotations
import os

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import norm

from models.gp import GaussianProcessC1
from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from evaluation.metrics import compute_metrics, print_table

DATA_ROOT = Path(os.environ.get("SCENE_DATA_ROOT", Path(__file__).parents[2] / "data"))
OUT_DIR   = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
OUT_DIR.mkdir(exist_ok=True)


def crps_gaussian(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    z  = (y - mu) / np.maximum(sigma, 1e-9)
    v  = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    return float(v.mean())


# ── GP C1 ─────────────────────────────────────────────────────────────────────

def run_gp_c1(dataset: LakeDataset) -> None:
    print("\n=== Gaussian Process C1 ===")
    gp = GaussianProcessC1(n_restarts=1)
    gp.fit(dataset.train)

    test_df = dataset.test.reset_index(drop=True)
    print(f"  {len(test_df)} test rows, {test_df['scene_time_beijing'].nunique()} scenes")
    print("  Predicting (this fits a GP per test row — ~1-2 min) ...")

    y_pred, mu_log, sigma_log = gp.predict(dataset, test_df)

    y_true = test_df["chl_mg_m3"].values
    m = compute_metrics(y_true, y_pred)
    m["method"] = "GP C1"

    y_log = np.log1p(y_true).astype(np.float32)
    m["CRPS_log1p"]  = crps_gaussian(mu_log.astype(np.float32),
                                     sigma_log.astype(np.float32), y_log)
    z_std = np.abs((y_log - mu_log) / np.maximum(sigma_log, 1e-6))
    m["Cov90_log1p"] = float((z_std < 1.645).mean())

    print_table([m], title="GP C1 — Test Set")
    print(f"  CRPS(log1p)={m['CRPS_log1p']:.4f}  Cov90={m['Cov90_log1p']:.3f}")

    pred_df = test_df[["scene_time_beijing", "station_name"]].copy()
    pred_df["chl_mg_m3"] = y_true
    pred_df["y_pred"]     = y_pred
    pred_df["y_pred_log"] = mu_log
    pred_df["sigma_log"]  = sigma_log
    pred_df.to_csv(OUT_DIR / "preds_gp_c1.csv", index=False)
    from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
    dump_from_predict_field(gp, dataset, OUT_DIR, "gp_c1")
    print("Saved: preds_gp_c1.csv")


# ── Regression Kriging C3 ─────────────────────────────────────────────────────

def _load_goci_at_stations(split_df: pd.DataFrame) -> dict[tuple[str, str], float]:
    """
    Load goci_norm_px at each (scene, station) pair via mmap cache.
    goci_norm_px = (chl − μ_scene) / max(σ_scene, 0.1) at the station pixel.
    Returns 0.0 for cloudy/missing pixels.
    """
    import json
    from dataset.scene import _apply_goci_norm

    cache_npy  = DATA_ROOT / "goci_cache.npy"
    cache_json = DATA_ROOT / "goci_scenes.json"
    if not (cache_npy.exists() and cache_json.exists()):
        print("  [WARN] goci_cache.npy not found; using 0 for all GOCI values")
        return {}

    mmap = np.load(cache_npy, mmap_mode="r")
    with open(cache_json) as f:
        goci_idx = json.load(f)

    pos_df = (
        split_df[["station_name", "grid_row", "grid_col"]]
        .drop_duplicates("station_name")
        .set_index("station_name")
    )

    result: dict[tuple[str, str], float] = {}
    for scene in split_df["scene_time_beijing"].unique():
        if scene not in goci_idx:
            continue
        g = _apply_goci_norm(mmap[goci_idx[scene]].astype(np.float32))
        for stn in split_df[split_df["scene_time_beijing"] == scene]["station_name"].unique():
            if stn not in pos_df.index:
                continue
            r, c = int(pos_df.loc[stn, "grid_row"]), int(pos_df.loc[stn, "grid_col"])
            if r < H_ORIG and c < W_ORIG and g[1, r, c] > 0:
                result[(scene, stn)] = float(g[0, r, c])   # goci_norm_px
            else:
                result[(scene, stn)] = 0.0

    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main(args):
    dataset = LakeDataset()
    dataset.load_lake_meta()

    run_gp_c1(dataset)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    main(p.parse_args())
