"""
scripts/run_fno.py
Train and evaluate FNO2d (Fourier Neural Operator) models.

Configuration:
  C1  sparse station context only
  C2  bias-corrected GOCI full image
  C3  bias-corrected GOCI + sparse station context
  C4  C3 + previous GOCI frame + lag-1 station observations

Loss: weighted Huber on log1p(CHL) at station pixels (L_direct).
      + optional λ·L_grad GOCI spatial gradient consistency (C2/C3/C4 only).
GOCI bias correction (C2/C3/C4): per-scene offset estimated from context stations.

Run from benchmarks/ root:
  python scripts/run_fno.py --config C1
  python scripts/run_fno.py --config C2 --epochs 50
  python scripts/run_fno.py --config C3 --epochs 50 --lambda-grad 0.3
  python scripts/run_fno.py --config C4 --epochs 50 --lambda-grad 0.3
"""
from __future__ import annotations

import argparse
import sys
import time
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset.scene import SceneDataset
from models.fno_official import FNO2d   # official neuralop FNO (ICLR'21)
from models.unet import goci_gradient_loss, gated_grad_loss
_OLCI_CH = {"C1": None, "C2": None, "C3": 11, "C4": 11}   # OLCI value channel per config
from evaluation.metrics import compute_metrics, print_table
from evaluation.structure import dump_cnn_fields

from dataset.scene import _DATA_ROOT as DATA_ROOT   # lake-agnostic (env SCENE_DATA_ROOT)
OUT_DIR   = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
CKPT_DIR  = OUT_DIR / "ckpts"
OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR.mkdir(exist_ok=True)


def build_loaders(df, config, batch_size, num_workers, pin_memory):
    def _ds(split, gate=False):
        sub = df[df["split"] == split].reset_index(drop=True)
        return SceneDataset(sub, config=config,
                                  full_df=df if config == "C4" else None,
                                  return_gate=gate)

    train_ds = _ds("train", gate=(config != "C1"))   # gates only for training
    val_ds   = _ds("val")
    test_ds  = _ds("test")
    print(f"  train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}")

    from dataset.scene import loader_kwargs
    kw = loader_kwargs(batch_size, num_workers, pin_memory)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
        test_ds,
    )


def extract_preds(Y_hat, rc):
    B = Y_hat.shape[0]
    return Y_hat[torch.arange(B, device=Y_hat.device), 0, rc[:, 0], rc[:, 1]]


def run_epoch(model, loader, optimizer, device, lambda_grad=0.0, olci_ch=None):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)   # GPU-accumulate; .item() once (no per-step sync)
    n = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            X, y, rc, w = batch[:4]
            wg = batch[4].to(device, non_blocking=True) if len(batch) > 4 else None
            wo = batch[5].to(device, non_blocking=True) if len(batch) > 5 else None
            X  = X.to(device, non_blocking=True)
            y  = y.to(device, non_blocking=True)
            rc = rc.to(device, non_blocking=True)
            w  = w.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                Y_hat    = model(X)
                preds    = extract_preds(Y_hat, rc)
                l_direct = (w * F.huber_loss(preds, y, reduction="none", delta=1.0)).mean()
                loss     = l_direct
                if lambda_grad > 0.0:
                    l_grad = (gated_grad_loss(Y_hat, X, wg, wo, olci_ch=olci_ch)
                              if wg is not None else
                              goci_gradient_loss(Y_hat, X, mode="cosine"))
                    loss = loss + lambda_grad * l_grad

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += l_direct.detach() * len(y)
            n += len(y)
    return (total_loss / max(n, 1)).item()


@torch.no_grad()
def evaluate(model, loader, device, df_test):
    model.eval()
    all_preds = []
    for X, y, rc, w in loader:
        X  = X.to(device, non_blocking=True)
        rc = rc.to(device, non_blocking=True)
        preds = extract_preds(model(X), rc)
        all_preds.extend(np.expm1(preds.cpu().numpy()).tolist())

    pred_df = df_test._df[["scene_time_beijing", "station_name"]].copy()
    pred_df["chl_mg_m3"] = df_test._df["chl_mg_m3"].values
    pred_df["y_pred"] = np.clip(all_preds, 0.0, None)
    m = compute_metrics(pred_df["chl_mg_m3"].values, pred_df["y_pred"].values)
    return m, pred_df


def main(args):
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(f"  FNO2d  config={args.config}  modes={args.modes}×{args.modes}  "
          f"width={args.width}  depth={args.depth}  device={device}")
    print(f"{'='*65}")

    df = pd.read_csv(DATA_ROOT / "split_index.csv")
    df["chl_mg_m3"] = df["chl_value"] * 1000.0

    n_in  = SceneDataset.N_CH[args.config]
    model = FNO2d(n_in=n_in, width=args.width, depth=args.depth,
                  modes1=args.modes, modes2=args.modes).to(device)
    print(f"  Parameters: {model.n_params():,}")

    train_loader, val_loader, test_loader, test_ds = build_loaders(
        df, args.config, args.batch_size, args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    lam_str   = f"_gcos{args.lambda_grad:.2f}".replace(".", "p") if args.lambda_grad > 0 else ""
    slug      = f"fno_{args.config.lower()}{lam_str}"
    slug += f"_s{args.seed}"   # per-seed suffix (uniform _s{seed})
    best_val  = float("inf")
    patience  = 0
    ckpt_path = CKPT_DIR / f"{slug}.pt"

    # --evaluate: load the existing checkpoint and skip training (for post-hoc field dumps).
    if args.evaluate and ckpt_path.exists():
        _sd = torch.load(ckpt_path, map_location=device, weights_only=False)
        _sd.pop("_metadata", None)
        model.load_state_dict(_sd)
        metrics, pred_df = evaluate(model, test_loader, device, test_ds)
        metrics["method"] = f"FNO {args.config}"
        dump_cnn_fields(model, test_loader,
                        test_ds._df["scene_time_beijing"].astype(str).tolist(),
                        OUT_DIR, slug, device)
        pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
        print_table([metrics], title=f"FNO {args.config} — Test Set (--evaluate)")
        print(f"Saved: preds_{slug}.csv  |  checkpoint: {ckpt_path.name}")
        return

    print(f"\n{'Epoch':>5}  {'TrainLoss':>10}  {'ValLoss':>8}  {'Time(s)':>8}")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimizer, device, args.lambda_grad,
                       olci_ch=_OLCI_CH[args.config])
        vl = run_epoch(model, val_loader,   None,      device, 0.0)
        scheduler.step()

        if vl < best_val:
            best_val  = vl
            patience  = 0
            torch.save(model.state_dict(), ckpt_path)
            mark = " *"
        else:
            patience += 1
            mark = ""

        print(f"{epoch:5d}  {tr:10.5f}  {vl:8.5f}  {time.time()-t0:8.1f}{mark}")
        if patience >= args.patience:
            print(f"  Early stopping at epoch {epoch}.")
            break

    # weights_only=False is INTENTIONAL: this ckpt carries a _metadata entry that
    # weights_only=True rejects. Safe here because ckpts are self-produced (not untrusted input).
    _sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    _sd.pop("_metadata", None)          # drop the stray _metadata key before load_state_dict
    model.load_state_dict(_sd)
    metrics, pred_df = evaluate(model, test_loader, device, test_ds)
    metrics["method"] = f"FNO {args.config}"
    dump_cnn_fields(model, test_loader,
                    test_ds._df["scene_time_beijing"].astype(str).tolist(),
                    OUT_DIR, slug, device)

    pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
    print_table([metrics], title=f"FNO {args.config} — Test Set")
    print(f"Saved: preds_{slug}.csv  |  checkpoint: {ckpt_path.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",      default="C1",  choices=["C1", "C2", "C3", "C4"])
    p.add_argument("--epochs",      default=50,    type=int)
    p.add_argument("--batch-size",  default=32,    type=int)
    p.add_argument("--lr",          default=1e-3,  type=float)
    p.add_argument("--patience",    default=10,    type=int)
    p.add_argument("--num-workers", default=2,     type=int)
    p.add_argument("--width",       default=32,    type=int)
    p.add_argument("--depth",       default=4,     type=int)
    p.add_argument("--modes",       default=16,    type=int)
    p.add_argument("--lambda-grad", default=0.5,   type=float,
                   help="Weight for GOCI gradient consistency loss (0=disabled).")
    p.add_argument("--seed",         default=1,     type=int,
                   help="Random seed (default 1 for reproducibility).")
    p.add_argument("--evaluate",     action="store_true",
                   help="Load the existing checkpoint and evaluate/dump only (no training).")
    main(p.parse_args())
