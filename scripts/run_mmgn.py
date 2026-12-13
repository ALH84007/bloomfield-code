"""scripts/run_mmgn.py — MMGN (official INR, ICLR'24) C1/C3.
C1: coords-only INR; C3: coords + goci_norm@coordinate (dual-source conditioning).
Per-scene latent auto-decoding; LOO excludes target from context.
  python scripts/run_mmgn.py --config C3 [--device cuda] [--epochs 200]
"""
import sys, argparse; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch, random
import os
from pathlib import Path
from dataset.lake_dataset import LakeDataset
from models.mmgn import MMGNBaseline
from evaluation.metrics import compute_metrics, print_table
from evaluation.structure import dump_from_predict_field
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))

def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    ds = LakeDataset(); test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    m = MMGNBaseline(config=a.config, epochs=a.epochs, device=a.device, seed=a.seed).fit(ds)
    p = np.clip(m.predict(ds, test), 0, None)
    slug = f"mmgn_{a.config.lower()}"
    slug += f"_s{a.seed}"   # per-seed suffix (uniform _s{seed})
    pdf = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy(); pdf["y_pred"] = p
    pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
    dump_from_predict_field(m, ds, OUT, slug)   # dense-field dump (opt-in SCENE_DUMP_FIELDS=1)
    met = compute_metrics(test["chl_mg_m3"].values, p); met["method"] = f"MMGN {a.config}"
    pd.DataFrame([met]).to_csv(OUT / f"results_{slug}.csv", index=False)
    print_table([met], title=f"MMGN (official INR, ICLR'24) {a.config} — Test")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="C3", choices=["C1", "C2", "C3"])
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1)
    main(p.parse_args())
