"""
scripts/run_darkfarseer.py
Run DarkFarseer (arXiv:2501.02808, 2025) — latest inductive spatio-temporal
kriging SOTA — on the lake C1 station graph (no GOCI).

Run from benchmarks/ root:
  python scripts/run_darkfarseer.py [--epochs 120] [--smoke]

Outputs (benchmarks/outputs/):
  preds_darkfarseer_c1.csv
  results_darkfarseer_c1.csv
"""
import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import torch

from dataset.lake_dataset import LakeDataset
from dataset.scene import W_LOOKBACK   # unified C4 look-back window (=12)
from models.darkfarseer import DarkFarseerBaseline
from evaluation.metrics import compute_metrics, print_table

OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
OUT.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--time_window", type=int, default=W_LOOKBACK)  # unified C4 W=12
    ap.add_argument("--knn", type=int, default=3)
    ap.add_argument("--eta", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="2-epoch pipeline test")
    args = ap.parse_args()

    import random
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    ds = LakeDataset()
    ds.load_lake_meta()
    test_df = ds.test
    print(f"Test rows: {len(test_df):,}")

    model = DarkFarseerBaseline(
        hidden=args.hidden, time_window=args.time_window, knn=args.knn,
        eta=args.eta, epochs=2 if args.smoke else args.epochs, seed=args.seed,
    )
    model.fit(ds)

    preds = model.predict(ds, test_df)
    pred_df = test_df[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pred_df["y_pred"] = preds
    tag = "_smoke" if args.smoke else ""
    sfx = f"_s{args.seed}"   # per-seed suffix
    pred_df.to_csv(OUT / f"preds_darkfarseer_c1{tag}{sfx}.csv", index=False)
    from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
    dump_from_predict_field(model, ds, OUT, f"darkfarseer_c1{tag}{sfx}")

    m = compute_metrics(test_df["chl_mg_m3"].values, preds)
    m["method"] = "DarkFarseer"
    print_table([m], title="DarkFarseer (C1 station kriging) — Test Set")
    pd.DataFrame([m]).to_csv(OUT / f"results_darkfarseer_c1{tag}{sfx}.csv", index=False)
    print(f"Saved preds_darkfarseer_c1{tag}.csv")


if __name__ == "__main__":
    main()
