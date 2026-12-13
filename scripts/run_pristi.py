"""scripts/run_pristi.py — PriSTI (official, ICDE'23) C1/C3.
C1: neighbour-temporal conditional diffusion (coeffs=interp); C3: native GOCI
conditioning (coeffs=goci_norm@stations). Strict whole-column LOO.
  python scripts/run_pristi.py --config C3 [--device cuda] [--epochs 100]
"""
import sys, argparse; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch, random
import os
from pathlib import Path
from dataset.lake_dataset import LakeDataset
from models.pristi import PriSTIBaseline
from evaluation.metrics import compute_metrics, print_table
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))

def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ds = LakeDataset(); test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    m = PriSTIBaseline(config=a.config, epochs=a.epochs, batch_size=a.batch_size,
                       patience=a.patience, device=a.device, seed=a.seed).fit(ds)
    p = np.clip(m.predict(ds, test, n_samples=a.n_samples), 0, None)
    slug = f"pristi_{a.config.lower()}"
    slug += f"_s{a.seed}"   # per-seed suffix (uniform _s{seed})
    pdf = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy(); pdf["y_pred"] = p
    pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
    met = compute_metrics(test["chl_mg_m3"].values, p); met["method"] = f"PriSTI {a.config}"
    pd.DataFrame([met]).to_csv(OUT / f"results_{slug}.csv", index=False)
    print_table([met], title=f"PriSTI (official, ICDE'23) {a.config} — Test")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="C3", choices=["C1", "C2", "C3"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15, help="early-stop on training-loss plateau (uniform across diffusion)")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=16)
    p.add_argument("--n-samples", dest="n_samples", type=int, default=4)   # median needs few; sigma from conformal
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1)
    main(p.parse_args())
