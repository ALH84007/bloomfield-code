"""scripts/run_ignnk_sat.py
IGNNK (official D_GCN diffusion conv, vendored) at the FUSION configs C2 / C3.

Same architecture and protocol as scripts/run_ignnk.py (the C1 row); the only
difference is the satellite node features appended to the first D_GCN layer:

  C2 : + [goci_norm_px, goci_valid]                                     (n_sat = 2)
  C3 : + [goci_norm_px, goci_valid, olci_norm_px, olci_valid]           (n_sat = 4)

Output slugs are ignnk_c2 / ignnk_c3 (+ _s{seed}), so ci_axes.py and struct_axes.py
group them with the C1 IGNNK row as configs of the same model.

  python scripts/run_ignnk_sat.py --config C2 --seed 1 --device cpu
  python scripts/run_ignnk_sat.py --config C3 --seed 1 --device cpu

Outputs (under $SCENE_OUT, default benchmarks/outputs/):
  preds_ignnk_c2_s1.csv   results_ignnk_c2_s1.csv   fields/ignnk_c2_s1.npz
  preds_ignnk_c3_s1.csv   results_ignnk_c3_s1.csv   fields/ignnk_c3_s1.npz
"""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np, pandas as pd, torch

from dataset.lake_dataset import LakeDataset
from models.ignnk_sat import IGNNKSat
from evaluation.metrics import compute_metrics, per_group_metrics, print_table

OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
OUT.mkdir(parents=True, exist_ok=True)

SLUG = {"C2": "ignnk_c2", "C3": "ignnk_c3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="C2", choices=["C2", "C3"])
    ap.add_argument("--window", type=int, default=12)   # unified W=12 (no self-history)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--slug", default=None, help="override output slug (default ignnk_c2/ignnk_c3)")
    a = ap.parse_args()

    import random
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    slug = a.slug or SLUG[a.config]
    slug += f"_s{a.seed}"                     # per-seed suffix (uniform _s{seed})

    print(f"\n{'='*66}")
    print(f"  IGNNK (official D_GCN) + satellite node features  config={a.config}  "
          f"window={a.window}  device={a.device}  seed={a.seed}")
    print(f"{'='*66}", flush=True)

    ds = LakeDataset()
    ds.load_lake_meta()
    test = ds.test.copy(); test["chl_mg_m3"] = test["chl_value"] * 1000.0
    print(f"  Train: {len(ds.train):,}   Test: {len(test):,}", flush=True)

    m = IGNNKSat(config=a.config, window=a.window, hidden=a.hidden, order=a.order,
                 epochs=a.epochs, device=a.device, seed=a.seed).fit(ds)
    print(f"  Model parameters: {sum(p.numel() for p in m.net.parameters()):,}", flush=True)

    preds = np.clip(m.predict(ds, test), 0, None)
    pred_df = test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pred_df["y_pred"] = preds
    pred_df.to_csv(OUT / f"preds_{slug}.csv", index=False)

    from evaluation.structure import dump_from_predict_field   # dense two-satellite structure (Q3)
    dump_from_predict_field(m, ds, OUT, slug)

    met = compute_metrics(test["chl_mg_m3"].values, preds); met["method"] = slug
    print_table([met], title=f"IGNNK {a.config} (D_GCN + satellite nodes, window={a.window}) — Test")
    grp = per_group_metrics(pred_df, "chl_mg_m3", "y_pred", "station_name")
    print(f"\nIGNNK-{a.config} — per-station:\n", grp.to_string())
    pd.DataFrame([met]).to_csv(OUT / f"results_{slug}.csv", index=False)
    print(f"\nSaved preds_{slug}.csv  results_{slug}.csv", flush=True)


if __name__ == "__main__":
    main()
