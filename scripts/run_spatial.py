"""
scripts/run_spatial.py
Run C1 spatial baselines: Climate Mean, IDW (p=2), Ordinary Kriging.
Leave-target-out: target station's CHL is excluded from context.

Run from benchmarks/ root:
  python scripts/run_spatial.py

Outputs (benchmarks/outputs/):
  preds_climate.csv, preds_idw.csv, preds_kriging.csv
  results_spatial.csv   — aggregated metrics table
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd

from dataset.lake_dataset import LakeDataset
from models.trivial import ClimateMean
from models.spatial import IDWInterpolator, OrdinaryKrigingInterpolator
from evaluation.metrics import compute_metrics, per_group_metrics, print_table

OUT_DIR = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
OUT_DIR.mkdir(exist_ok=True)


def run(dataset: LakeDataset) -> None:
    train_df = dataset.train
    test_df  = dataset.test
    print(f"Train {len(train_df):,}  |  Test {len(test_df):,}")

    methods = {
        "Climate Mean": ClimateMean(),
        "IDW (p=2)":    IDWInterpolator(p=2.0),
        "Kriging (OK)": OrdinaryKrigingInterpolator(),  # spherical variogram (default)
    }
    for m in methods.values():
        m.fit(train_df)

    summary_rows = []
    for name, model in methods.items():
        print(f"\nPredicting: {name} ...")
        if hasattr(model, "predict") and "dataset" in model.predict.__code__.co_varnames:
            preds = model.predict(dataset, test_df)
        else:
            preds = model.predict(test_df)

        # Save predictions
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        pred_df = test_df[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
        pred_df["y_pred"] = preds
        pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
        from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
        dump_from_predict_field(model, dataset, OUT_DIR, slug)

        m = compute_metrics(test_df["chl_mg_m3"].values, preds)
        m["method"] = name
        summary_rows.append(m)

    print_table(summary_rows, title="C1 Spatial Baselines — Test Set")

    # Per-station breakdown (Kriging as representative)
    preds_krig = pd.read_csv(OUT_DIR / "preds_kriging_ok.csv")
    grp = per_group_metrics(preds_krig, "chl_mg_m3", "y_pred", "station_name")
    print("\nKriging — per-station:\n", grp.to_string())

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "results_spatial.csv", index=False)
    print(f"\nSaved results_spatial.csv")


if __name__ == "__main__":
    dataset = LakeDataset()
    run(dataset)
