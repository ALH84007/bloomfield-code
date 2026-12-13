"""
scripts/run_ggnet.py
Run GgNet (De Felice et al., ICLR 2024) — C3-native covariate virtual sensing —
on the lake. Official GGNetModel vendored from the cloned repo; lake adapter in
models/ggnet.py.

  C1 : CHL only (1 variable, location-graph kriging)
  C3 : CHL + GOCI@station covariate (2 variables, nested location x variable graph)

Run from benchmarks/:
  python scripts/run_ggnet.py --config C3 [--epochs 80]
"""
import argparse, sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch
from dataset.lake_dataset import LakeDataset
from models.ggnet import GgNetBaseline
from evaluation.metrics import compute_metrics, print_table

OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs"))); OUT.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="C3", choices=["C1", "C2", "C3"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--window", type=int, default=12)   # unified W=12 (was 6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import random; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    ds = LakeDataset()
    test_df = ds.test.copy(); test_df["chl_mg_m3"] = test_df["chl_value"] * 1000.0
    m = GgNetBaseline(config=a.config, window=a.window, epochs=a.epochs,
                      device="cuda", seed=a.seed).fit(ds)
    preds = m.predict(ds, test_df)
    pred_df = test_df[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pred_df["y_pred"] = np.clip(preds, 0, None)
    sfx = f"_s{a.seed}"   # per-seed suffix
    pred_df.to_csv(OUT / f"preds_ggnet_{a.config.lower()}{sfx}.csv", index=False)
    from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
    dump_from_predict_field(m, ds, OUT, f"ggnet_{a.config.lower()}{sfx}")
    met = compute_metrics(test_df["chl_mg_m3"].values, np.clip(preds, 0, None))
    met["method"] = f"GgNet {a.config}"
    print_table([met], title=f"GgNet {a.config} (ICLR 2024) — Test")
    pd.DataFrame([met]).to_csv(OUT / f"results_ggnet_{a.config.lower()}{sfx}.csv", index=False)
    print(f"Saved preds_ggnet_{a.config.lower()}.csv")


if __name__ == "__main__":
    main()
