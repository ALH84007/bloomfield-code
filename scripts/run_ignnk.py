"""scripts/run_ignnk.py
Faithful IGNNK (official D_GCN diffusion conv, vendored) — C1 spatial baseline.
window=1 keeps the C1 information set (concurrent neighbour stations only);
the fidelity fix vs the old models/ignnk.py is the order-K diffusion conv.

  python scripts/run_ignnk.py [--window 1] [--epochs 100]
"""
import argparse, sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch
from dataset.lake_dataset import LakeDataset
from models.ignnk import IGNNK
from evaluation.metrics import compute_metrics, print_table

OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=12)   # unified W=12 (fair spatiotemporal, no self-history)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--target-history", action="store_true",
                    help="IGNNK-T self-history variant (upper-bound). Default off = correct held-out.")
    ap.add_argument("--slug", default="ignnk", help="output slug: preds_{slug}.csv")
    a = ap.parse_args()
    import random; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    ds = LakeDataset()
    test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    m = IGNNK(window=a.window, hidden=a.hidden, order=a.order, epochs=a.epochs,
                      device=a.device, seed=a.seed, target_history=a.target_history).fit(ds)
    preds = np.clip(m.predict(ds, test), 0, None)
    pred_df = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pred_df["y_pred"] = preds
    if a.slug == "ignnk": a.slug += f"_s{a.seed}"   # per-seed suffix (default slug only)
    pred_df.to_csv(OUT / f"preds_{a.slug}.csv", index=False)
    from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
    dump_from_predict_field(m, ds, OUT, a.slug)
    met = compute_metrics(test["chl_mg_m3"].values, preds); met["method"] = a.slug
    print_table([met], title=f"IGNNK (D_GCN, window={a.window}, target_hist={a.target_history}) — Test")
    pd.DataFrame([met]).to_csv(OUT / f"results_{a.slug}.csv", index=False)


if __name__ == "__main__":
    main()
