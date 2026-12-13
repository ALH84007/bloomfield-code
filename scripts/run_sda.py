"""scripts/run_sda.py — SDA (score-based data assimilation) C3.
SDA is inherently a C3 fusion method (needs station + GOCI), so C3 only.
Fair template: mirrors 30_run_pristi.py (same LOO, epochs, seeds, best-restore inside the
class, standard preds output, lake-agnostic via dataset.scene env paths).
  python scripts/run_sda.py --config C3 [--device cuda] [--epochs 200] [--seed 1]
"""
import sys, argparse; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch, random
import os
from pathlib import Path
from dataset.lake_dataset import LakeDataset
from models.sda import SDABaseline
from evaluation.metrics import compute_metrics, print_table
from evaluation.structure import dump_from_predict_field   # dense structure axis (Q3)
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))

def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ds = LakeDataset(); test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    m = SDABaseline(config=a.config, epochs=a.epochs, batch_size=a.batch_size,
                 patience=a.patience, device=a.device, seed=a.seed).fit(ds)
    slug = f"sda_{a.config.lower()}_s{a.seed}"   # per-seed suffix (uniform _s{seed})
    # STRUCTURE AXIS FIRST (low memory) before the expensive station-LOO predict, so structure survives
    # a predict() OOM under contention. Skip if already dumped (retry-safe).
    if not (OUT / "fields" / f"{slug}.npz").exists():
        dump_from_predict_field(m, ds, OUT, slug)
    p = np.clip(m.predict(ds, test, n_samples=a.n_samples), 0, None)
    pdf = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy(); pdf["y_pred"] = p
    pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
    met = compute_metrics(test["chl_mg_m3"].values, p); met["method"] = f"SDA {a.config}"
    pd.DataFrame([met]).to_csv(OUT / f"results_{slug}.csv", index=False)
    print_table([met], title=f"SDA (score-based data assimilation) {a.config} — Test")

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
