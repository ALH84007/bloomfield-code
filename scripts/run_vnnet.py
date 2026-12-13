"""
scripts/run_vnnet.py
Train and evaluate VN-Net (C3) using the OFFICIAL LGVNFM fusion (vnnet_faithful).

VN-Net: station-graph GCN + satellite image branch, fused by the official
Local-Global Visual-Numerical Fusion (LGVNFM, BUPT-PRIS-727/VN-Net). The image
branch is two-satellite (C3): GOCI + OLCI as separate channels.

Run from benchmarks/ root:
  python scripts/run_vnnet.py --device cuda --epochs 200 --seed 1

Configs: C2 = GOCI only; C3 = GOCI + OLCI (two-satellite). The C3-C2 delta isolates OLCI.

Outputs (benchmarks/outputs/):  preds_vnnet_{c2,c3}.csv / results_vnnet_{c2,c3}.csv
"""
import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd

from dataset.lake_dataset import LakeDataset
from models.vnnet import VNNetBaseline
from evaluation.metrics import compute_metrics, per_group_metrics, print_table

OUT_DIR = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
OUT_DIR.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",     default="C3", choices=["C2", "C3"])
    ap.add_argument("--d_node",     type=int,   default=32)
    ap.add_argument("--epochs",     type=int,   default=80)
    ap.add_argument("--lr",         type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int,   default=16)
    ap.add_argument("--patience",   type=int,   default=15,
                    help="accepted for orchestrator fairness; the faithful model uses "
                         "internal best-epoch restore over a val split.")
    ap.add_argument("--device",     default="cuda")
    ap.add_argument("--seed",       type=int,   default=1)
    args = ap.parse_args()

    dataset = LakeDataset()
    dataset.load_lake_meta()
    test_df = dataset.test
    print(f"VN-Net (official LGVNFM, {args.config})  device={args.device}  "
          f"epochs={args.epochs}  seed={args.seed}\nTest rows: {len(test_df):,}")

    model = VNNetBaseline(
        config     = args.config,
        d_node     = args.d_node,
        epochs     = args.epochs,
        lr         = args.lr,
        batch_size = args.batch_size,
        device     = args.device,
        seed       = args.seed,
    )
    model.fit(dataset)
    preds = model.predict(dataset, test_df)

    cfg = args.config.lower()
    pred_df = test_df[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pred_df["y_pred"] = preds
    sfx = f"_s{args.seed}"   # per-seed suffix
    pred_df.to_csv(OUT_DIR / f"preds_vnnet_{cfg}{sfx}.csv", index=False)
    from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
    dump_from_predict_field(model, dataset, OUT_DIR, f"vnnet_{cfg}{sfx}")

    m = compute_metrics(test_df["chl_mg_m3"].values, preds)
    m["method"] = f"VN-Net {args.config}"
    print_table([m], title=f"VN-Net (official LGVNFM, {args.config}) — Test Set")

    grp = per_group_metrics(pred_df, "chl_mg_m3", "y_pred", "station_name")
    print("\nVN-Net — per-station:\n", grp.to_string())

    pd.DataFrame([m]).to_csv(OUT_DIR / f"results_vnnet_{cfg}{sfx}.csv", index=False)
    print(f"\nSaved preds_vnnet_{cfg}{sfx}.csv, results_vnnet_{cfg}{sfx}.csv")


if __name__ == "__main__":
    main()
