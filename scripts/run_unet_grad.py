"""
scripts/04c_run_unet_grad.py
U-Net with GOCI spatial gradient supervision (L_direct + λ·L_grad).

Motivation
----------
GOCI absolute CHL values are systematically biased (r=0.001 vs stations,
global offset −7.9 mg/m³ rising to −151 mg/m³ at high CHL).  Zero-filling
cloud-covered pixels during training lets this bias corrupt CNN gradients →
U-Net C3 SS = −13.9% vs C1 +15.6%.

Spatial *gradients* of GOCI are less affected by additive/multiplicative bias
and encode real bloom spatial structure.  We supervise:
  L_grad = MSE(∇pred, ∇goci)  over pixels where both neighbors are GOCI-valid.

The gradient loss is automatically zero for C1 (no GOCI channels) and for
fully-clouded scenes (all mask pixels = 0).

Run from benchmarks/ root:
  # Before/after comparison
  python scripts/04c_run_unet_grad.py --config C3 --lambda-grad 0.0  # baseline equiv
  python scripts/04c_run_unet_grad.py --config C3 --lambda-grad 0.1
  python scripts/04c_run_unet_grad.py --config C3 --lambda-grad 0.3
  python scripts/04c_run_unet_grad.py --config C4 --lambda-grad 0.1
"""
from __future__ import annotations

import argparse
import random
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
from models.unet import UNet, goci_gradient_loss, gated_grad_loss

# OLCI value-channel index per config (mask = +1); None for C1. See dataset/scene.py.
_OLCI_CH = {"C1": None, "C2": None, "C3": 11, "C4": 11}
from evaluation.metrics import compute_metrics, print_table
from evaluation.structure import dump_cnn_fields   # dense-structure field dump (opt-in SCENE_DUMP_FIELDS=1)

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

    from dataset.scene import loader_kwargs
    kw = loader_kwargs(batch_size, num_workers, pin_memory)
    # Only the TRAIN loader needs gates (val runs with lambda_grad=0; test uses evaluate()).
    tr = DataLoader(_ds("train", gate=(config != "C1")), shuffle=True,  **kw)
    va = DataLoader(_ds("val"),   shuffle=False, **kw)
    te = DataLoader(_ds("test"),  shuffle=False, **kw)
    print(f"  train={len(tr.dataset):,}  val={len(va.dataset):,}  test={len(te.dataset):,}")
    return tr, va, te


def extract_preds(Y_hat, rc):
    B = Y_hat.shape[0]
    return Y_hat[torch.arange(B, device=Y_hat.device), 0, rc[:, 0], rc[:, 1]]


def run_epoch(model, loader, optimizer, device, lambda_grad, accum_steps=1,
              grad_mode="cosine", olci_ch=None):
    """
    accum_steps: gradient accumulation steps.
    Effective batch size = loader.batch_size × accum_steps.
    Peak GPU memory is determined by loader.batch_size only.
    When the loader yields per-scene reliability gates (6-tuple), the gradient loss is the
    per-satellite station-gated `gated_grad_loss`; otherwise it falls back to the ungated
    `goci_gradient_loss` (used only if gates are absent).
    """
    training = optimizer is not None
    model.train(training)
    # accumulate losses ON the GPU (sync once at epoch end). Calling .item() every step forces a
    # GPU->CPU sync that blocks pipelining and idles a fast GPU -- a big slowdown at scale.
    total_loss = torch.zeros((), device=device)
    total_grad_loss = torch.zeros((), device=device)
    n = 0

    if training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        for batch_idx, batch in enumerate(loader):
            X, y, rc, w = batch[:4]
            wg = batch[4].to(device, non_blocking=True) if len(batch) > 4 else None
            wo = batch[5].to(device, non_blocking=True) if len(batch) > 5 else None
            X  = X.to(device,  non_blocking=True)
            y  = y.to(device,  non_blocking=True)
            rc = rc.to(device, non_blocking=True)
            w  = w.to(device,  non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                Y_hat    = model(X)                           # (B,1,H_ORIG,W_ORIG)
                preds    = extract_preds(Y_hat, rc)
                l_direct = (w * F.huber_loss(preds, y, reduction="none", delta=1.0)).mean()

                if lambda_grad > 0.0:
                    if wg is not None:
                        l_grad = gated_grad_loss(Y_hat, X, wg, wo, olci_ch=olci_ch)
                    else:
                        l_grad = goci_gradient_loss(Y_hat, X, mode=grad_mode)
                    loss   = l_direct + lambda_grad * l_grad
                else:
                    l_grad = torch.zeros(1, device=device)
                    loss   = l_direct

            if training:
                (loss / accum_steps).backward()
                is_update_step = ((batch_idx + 1) % accum_steps == 0 or
                                  (batch_idx + 1) == len(loader))
                if is_update_step:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            total_loss      += l_direct.detach() * len(y)
            total_grad_loss += l_grad.detach().reshape(()) * len(y)
            n += len(y)

    return (total_loss / max(n, 1)).item(), (total_grad_loss / max(n, 1)).item()


@torch.no_grad()
def evaluate(model, loader, device, df_test):
    model.eval()
    all_preds = []
    for X, y, rc, w in loader:
        X  = X.to(device,  non_blocking=True)
        rc = rc.to(device, non_blocking=True)
        preds = extract_preds(model(X), rc)
        all_preds.extend(np.expm1(preds.cpu().numpy()).tolist())

    pred_df = df_test[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pred_df["y_pred"] = np.clip(all_preds, 0.0, None)
    m = compute_metrics(pred_df["chl_mg_m3"].values, pred_df["y_pred"].values)
    return m, pred_df


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    lam_str  = f"{args.lambda_grad:.2f}".replace(".", "p")
    tag      = "gcos" if args.grad_loss_type == "cosine" else "grad"
    slug     = f"unet_{args.config.lower()}_{tag}{lam_str}"
    slug += f"_s{args.seed}"   # per-seed suffix (uniform _s{seed})
    seed_info = f"  seed={args.seed}" if args.seed is not None else ""
    print(f"\n{'='*65}")
    print(f"  U-Net+GradLoss  config={args.config}  λ_grad={args.lambda_grad}  device={device}{seed_info}")
    print(f"{'='*65}")

    df   = pd.read_csv(DATA_ROOT / "split_index.csv")
    df["chl_mg_m3"] = df["chl_value"] * 1000.0
    n_in = SceneDataset.N_CH[args.config]
    model = UNet(n_in=n_in, encoder=args.encoder).to(device)
    print(f"  Parameters: {model.n_params():,}")

    train_loader, val_loader, test_loader = build_loaders(
        df, args.config, args.batch_size, args.num_workers, use_cuda
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    ckpt_path     = CKPT_DIR / f"{slug}_{args.encoder}.pt"
    best_val_loss = float("inf")
    patience_cnt  = 0

    if args.evaluate:
        if not ckpt_path.exists():
            raise RuntimeError(f"Checkpoint not found: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        df_test = df[df["split"] == "test"].reset_index(drop=True)
        m, pred_df = evaluate(model, test_loader, device, df_test)
        m["method"] = slug
        pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
        dump_cnn_fields(model, test_loader, df_test["scene_time_beijing"].astype(str).tolist(), OUT_DIR, slug, device)
        print_table([m], title=f"U-Net+GradLoss {args.config} λ={args.lambda_grad} — Test")
        return

    eff_bs = args.batch_size * args.accum_steps
    print(f"  Effective batch size: {args.batch_size} × {args.accum_steps} accum = {eff_bs}")
    print(f"\n{'Epoch':>5}  {'L_dir':>8}  {'L_grad':>8}  {'ValDir':>8}  {'Time':>6}")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_dir, tr_grad = run_epoch(model, train_loader, optimizer, device,
                                    args.lambda_grad, args.accum_steps,
                                    grad_mode=args.grad_loss_type,
                                    olci_ch=_OLCI_CH[args.config])
        va_dir, _       = run_epoch(model, val_loader,   None,      device, 0.0, 1)
        scheduler.step()

        improved = va_dir < best_val_loss
        if improved:
            best_val_loss = va_dir
            patience_cnt  = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_cnt += 1

        mark = " *" if improved else ""
        print(f"{epoch:5d}  {tr_dir:8.5f}  {tr_grad:8.5f}  {va_dir:8.5f}  {time.time()-t0:6.1f}{mark}")

        if patience_cnt >= args.patience:
            print(f"  Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    m, pred_df = evaluate(model, test_loader, device, df_test)
    m["method"] = slug

    pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
    dump_cnn_fields(model, test_loader, df_test["scene_time_beijing"].astype(str).tolist(), OUT_DIR, slug, device)
    print_table([m], title=f"U-Net+GradLoss {args.config} λ={args.lambda_grad} — Test")
    print(f"Saved: preds_{slug}.csv  |  ckpt: {ckpt_path.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",       default="C3",  choices=["C1", "C2", "C3", "C4"])
    p.add_argument("--encoder",      default="resnet18")
    p.add_argument("--lambda-grad",  default=0.5,   type=float,
                   help="Weight for GOCI gradient consistency loss (0 = disabled).")
    p.add_argument("--grad-loss-type", default="cosine", choices=["mse", "cosine"],
                   help="cosine=scale-free gradient-direction loss (default, matches fno); "
                        "mse=legacy magnitude MSE (unit-mismatched, distorts field — deprecated).")
    p.add_argument("--epochs",       default=50,    type=int)
    p.add_argument("--batch-size",   default=32,    type=int)   # fills idle VRAM; eff-batch 32 (accum=1)
    p.add_argument("--accum-steps",  default=1,     type=int,
                   help="Gradient accumulation steps. Effective batch = batch-size × accum-steps.")
    p.add_argument("--lr",           default=1e-3,  type=float)
    p.add_argument("--patience",     default=10,    type=int)
    p.add_argument("--num-workers",  default=2,     type=int)
    p.add_argument("--evaluate",     action="store_true")
    p.add_argument("--seed",         default=1,     type=int,
                   help="Random seed for reproducibility (default 1).")
    main(p.parse_args())
