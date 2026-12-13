"""scripts/run_imputeformer.py — ImputeFormer (official, KDD'24) C1.
Strict whole-column LOO (no self-history; fixed masking). Station-graph imputation.
  python scripts/run_imputeformer.py [--device cuda] [--epochs 80]
"""
import sys, argparse; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch, random
import os
from pathlib import Path
from dataset.lake_dataset import LakeDataset
from models.imputeformer import ImputeFormerBaseline
from evaluation.metrics import compute_metrics, print_table
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))

def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ds = LakeDataset(); test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    m = ImputeFormerBaseline(window=a.window, epochs=a.epochs, device=a.device, seed=a.seed).fit(ds)
    p = np.clip(m.predict(ds, test), 0, None)
    slug = "imputeformer_c1"
    slug += f"_s{a.seed}"   # per-seed suffix (uniform _s{seed})
    pdf = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy(); pdf["y_pred"] = p
    pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
    met = compute_metrics(test["chl_mg_m3"].values, p); met["method"] = "ImputeFormer C1"
    pd.DataFrame([met]).to_csv(OUT / f"results_{slug}.csv", index=False)
    print_table([met], title="ImputeFormer (official, KDD'24) C1 — Test")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1)
    main(p.parse_args())
