"""scripts/run_diffrecon.py — DiffRecon (conditional diffusion field reconstruction) C2/C3.
Satellite texture prior: C2 = GOCI-only, C3 = GOCI + OLCI (two-satellite). C1 is undefined
for this model (no satellite -> no dense field to learn a prior from). Fair template: same
LOO, epochs, seeds, best-restore inside the class, standard preds output, lake-agnostic.
  python scripts/run_diffrecon.py --config C3 [--device cuda] [--epochs 120] [--seed 1]
"""
import sys, argparse; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch, random
import os
from pathlib import Path
from dataset.lake_dataset import LakeDataset
from models.diffrecon import DiffReconBaseline
from evaluation.metrics import compute_metrics, print_table
from evaluation.structure import dump_from_predict_field   # dense structure axis (Q3)
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))

def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ds = LakeDataset(); test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    m = DiffReconBaseline(config=a.config, epochs=a.epochs, batch_size=a.batch_size,
                       patience=a.patience, device=a.device, seed=a.seed).fit(ds)
    slug = f"diffrecon_{a.config.lower()}_s{a.seed}"   # per-seed suffix (uniform _s{seed})
    # STRUCTURE AXIS FIRST: dump the dense field (low memory) before the expensive station-LOO predict,
    # so structure survives even if predict() OOMs under contention. Skip if already dumped (retry-safe).
    if not (OUT / "fields" / f"{slug}.npz").exists():
        dump_from_predict_field(m, ds, OUT, slug)
    p = np.clip(m.predict(ds, test, n_samples=a.n_samples), 0, None)
    pdf = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy(); pdf["y_pred"] = p
    pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
    met = compute_metrics(test["chl_mg_m3"].values, p); met["method"] = f"DiffRecon {a.config}"
    pd.DataFrame([met]).to_csv(OUT / f"results_{slug}.csv", index=False)
    print_table([met], title=f"DiffRecon (conditional diffusion) {a.config} — Test")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="C3", choices=["C2", "C3"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=15, help="early-stop on training-loss plateau (uniform across diffusion)")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=16)
    p.add_argument("--n-samples", dest="n_samples", type=int, default=4)   # median needs few; sigma from conformal
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1)
    main(p.parse_args())
