"""
scripts/run_fm.py
Train and evaluate Conditional Flow Matching models.

Pixel-space rectified flow: x₀~N(0,I) → x₁=bias-corrected GOCI field.
Station observations condition the velocity network via cross-attention.
No VAE pre-training required — single-stage training.

Configs (station tokens condition all via cross-attn; satellite enters as UNet input channels):
  C2: input = [x_t, GOCI(2)]            (3ch)  — single satellite
  C3: input = [x_t, GOCI(2), OLCI(2)]   (5ch)  — two-satellite (C3-C2 delta = OLCI)
  C4: input = C3 + prev GOCI(2)         (7ch)  — temporal

Run from benchmarks/ root:
  python scripts/run_fm.py --config C2
  python scripts/run_fm.py --config C3 --epochs 100 --fm-steps 20
  python scripts/run_fm.py --evaluate --config C2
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

from models.flowmatch import (
    VelocityUNet, sample_flow, euler_integrate,
    GOCIDiffDataset, FM_N_IN,
)
from evaluation.metrics import compute_metrics, print_table

from dataset.scene import _DATA_ROOT as DATA_ROOT   # lake-agnostic (env SCENE_DATA_ROOT)
from dataset.scene import H_ORIG, W_ORIG, H_PAD, W_PAD
OUT_DIR   = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))
CKPT_DIR  = OUT_DIR / "ckpts"
OUT_DIR.mkdir(exist_ok=True)
CKPT_DIR.mkdir(exist_ok=True)

L_STATION_W = 50.0   # up from 1.0: FM loss acts on 64,512 pixels, station anchor on 1


# ── Dataset and loading ───────────────────────────────────────────────────────

def _build_ctx_collate(batch):
    """Pad variable-length ctx_tokens to max in batch."""
    Xs, ys, rcs, ws, goci_y0s, ctxs = zip(*batch)
    max_len = max(c.shape[0] for c in ctxs)
    D       = ctxs[0].shape[1]
    # Ensure at least 1 key slot so cross-attention softmax is always defined.
    max_len = max(max_len, 1)
    ctx_pad = torch.zeros(len(ctxs), max_len, D)
    for i, c in enumerate(ctxs):
        ctx_pad[i, :c.shape[0]] = c
    return (torch.stack(Xs), torch.stack(ys), torch.stack(rcs),
            torch.stack(ws), torch.stack(goci_y0s), ctx_pad)


def _build_loaders(df, config, batch_size, num_workers, pin_memory, filter_empty=100):
    def _ds(split, filt):
        sub = df[df["split"] == split].reset_index(drop=True)
        return GOCIDiffDataset(sub, config=config,
                                filter_empty_goci=(filt if split == "train" else 0))
    train_ds = _ds("train", filter_empty)
    val_ds   = _ds("val",   0)
    test_ds  = _ds("test",  0)
    from dataset.scene import loader_kwargs
    kw = loader_kwargs(batch_size, num_workers, pin_memory)
    kw["collate_fn"] = _build_ctx_collate
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
        test_ds,
    )


# ── Extract GOCI spatial features from X ─────────────────────────────────────

def _goci_feat_from_X(X: torch.Tensor, config: str) -> torch.Tensor | None:
    """
    Return the satellite conditioning channels to concatenate with x_t. Canonical
    channel map (dataset/scene.py): ch0-1 = GOCI, ch11-12 = OLCI (second satellite),
    ch13-14 = most-recent previous GOCI frame (C4 temporal base=13).

    C2: [X[:,0:2]]                          — (B, 2, ...) current GOCI (single satellite)
    C3: [X[:,0:2], X[:,11:13]]              — (B, 4, ...) current GOCI + OLCI (two satellites)
    C4: [X[:,0:2], X[:,11:13], X[:,13:15]]  — (B, 6, ...) current GOCI + OLCI + prev GOCI
    """
    if config == "C2":
        return X[:, 0:2]                                           # GOCI only (single satellite)
    if config == "C3":
        return torch.cat([X[:, 0:2], X[:, 11:13]], dim=1)          # GOCI + OLCI
    # C4: GOCI + OLCI + most-recent previous GOCI frame
    return torch.cat([X[:, 0:2], X[:, 11:13], X[:, 13:15]], dim=1)


# ── Training epoch ────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, device, config):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device); n = 0   # GPU-accumulate; .item() once

    with torch.set_grad_enabled(training):
        for X, y, rc, w, goci_y0, ctx in loader:
            goci_y0 = goci_y0.to(device)     # (B, 1, H_ORIG, W_ORIG)
            ctx     = ctx.to(device)
            y       = y.to(device)
            rc      = rc.to(device)
            w       = w.to(device)
            X       = X.to(device)

            # Pad goci_y0 to model input resolution (H_PAD, W_PAD)
            x1 = F.pad(goci_y0, (0, W_PAD - W_ORIG, 0, H_PAD - H_ORIG))  # (B,1,H_PAD,W_PAD)

            # Sample flow interpolation: t, x_t, u_t
            t, x_t, u_t = sample_flow(x1)

            # Build UNet input: x_t + optional GOCI spatial channels
            goci_feat = _goci_feat_from_X(X, config)   # None for C2
            if goci_feat is not None:
                x_in = torch.cat([x_t, goci_feat], dim=1)   # (B, n_in, H_PAD, W_PAD)
            else:
                x_in = x_t                                   # (B, 1,   H_PAD, W_PAD)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                # Predict velocity
                v_pred = model(x_in, t, ctx)    # (B, 1, H_PAD, W_PAD)

                # Flow matching MSE loss
                loss_fm = F.mse_loss(v_pred, u_t)

                # Station anchor: one-step Euler estimate of x1 at station pixels
                x1_est = x_t + v_pred * (1.0 - t.view(-1, 1, 1, 1))

            x1_est_orig = x1_est[:, :, :H_ORIG, :W_ORIG]   # crop (fp32 outside autocast)
            B = rc.shape[0]
            preds_log = x1_est_orig.float()[torch.arange(B, device=device), 0, rc[:, 0], rc[:, 1]]
            loss_sta  = (w * F.huber_loss(preds_log, y, reduction="none", delta=1.0)).mean()

            loss = loss_fm + L_STATION_W * loss_sta

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.detach() * y.shape[0]
            n += y.shape[0]

    return (total_loss / max(n, 1)).item()


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_fm(model, loader, test_ds, device, config, n_steps, n_samples=10):
    model.eval()
    K           = n_samples
    all_mu_log  = []
    all_std_log = []
    # STRUCTURE AXIS: fm's sampled full field (x_orig) is a byproduct of the station prediction, so we
    # capture the mean-over-K field per scene here for free (dense two-satellite structure axis).
    _dump   = os.environ.get("SCENE_DUMP_FIELDS") == "1"
    _scenes = test_ds._df["scene_time_beijing"].astype(str).tolist() if _dump else None
    _seen   = {}; _row = 0

    for X, y, rc, w, goci_y0, ctx in loader:
        ctx      = ctx.to(device)
        rc       = rc.to(device)
        X        = X.to(device)
        B        = ctx.shape[0]
        arange_B = torch.arange(B, device=device)

        goci_feat = _goci_feat_from_X(X, config)

        # K independent Euler trajectories from different noise seeds
        k_preds_log = []
        fld_sum = np.zeros((B, H_ORIG, W_ORIG), np.float32) if (_dump and len(_seen) < 150) else None
        for _ in range(K):
            x_final  = euler_integrate(
                model      = model,
                ctx_tokens = ctx,
                x_shape    = (B, 1, H_PAD, W_PAD),
                goci_feat  = goci_feat,
                n_steps    = n_steps,
                device     = device,
            )
            x_orig = x_final[:, :, :H_ORIG, :W_ORIG]   # (B, 1, H_ORIG, W_ORIG), log1p space
            p_log  = x_orig[arange_B, 0, rc[:, 0], rc[:, 1]].cpu().numpy()
            k_preds_log.append(p_log)
            if fld_sum is not None:
                fld_sum += x_orig[:, 0].float().cpu().numpy()

        k_preds_log = np.stack(k_preds_log)   # (K, B) in log1p space
        mu_log  = k_preds_log.mean(axis=0)
        std_log = k_preds_log.std(axis=0).clip(min=1e-6)
        all_mu_log.extend(mu_log.tolist())
        all_std_log.extend(std_log.tolist())
        if fld_sum is not None:                        # mean field over K, -> CHL space, dedup by scene
            bf = np.expm1(np.clip(fld_sum / K, None, 9.0))
            for b in range(B):
                sc = _scenes[_row] if _row < len(_scenes) else None
                _row += 1
                if sc is not None and sc not in _seen and len(_seen) < 150:
                    _seen[sc] = bf[b]
        elif _dump:
            _row += B

    y_mg_m3     = test_ds._df["chl_mg_m3"].values
    mu_log_arr  = np.array(all_mu_log,  dtype=np.float32)
    std_log_arr = np.array(all_std_log, dtype=np.float32)
    y_pred      = np.clip(np.expm1(mu_log_arr), 0.0, None)
    m           = compute_metrics(y_mg_m3, y_pred)

    # Probabilistic metrics
    from evaluation.metrics import crps_gaussian
    y_log = np.log1p(y_mg_m3).astype(np.float32)
    m["CRPS_log1p"]  = crps_gaussian(mu_log_arr, std_log_arr, y_log)
    z_std = np.abs((y_log - mu_log_arr) / np.maximum(std_log_arr, 1e-6))
    m["Cov90_log1p"] = float((z_std < 1.645).mean())

    return m, y_mg_m3, y_pred, mu_log_arr, std_log_arr, _seen


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    import random
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    sfx = f"_s{args.seed}"   # per-seed suffix
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}")
    print(f"  Flow Matching  config={args.config}  seed={args.seed}  device={device}")
    print(f"{'='*65}")

    df = pd.read_csv(DATA_ROOT / "split_index.csv")
    df["chl_mg_m3"] = df["chl_value"] * 1000.0

    ckpt_path = CKPT_DIR / f"fm_{args.config.lower()}{sfx}.pt"   # seed in ckpt: avoid concurrent collision

    n_in  = FM_N_IN[args.config]
    model = VelocityUNet(n_in=n_in, width=args.width).to(device)
    print(f"  VelocityUNet n_in={n_in}  parameters: {model.n_params():,}")

    if args.evaluate:
        if not ckpt_path.exists():
            raise RuntimeError(f"Checkpoint not found: {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        _, _, test_loader, test_ds = _build_loaders(
            df, args.config, args.batch_size, args.num_workers,
            pin_memory=(device.type == "cuda"), filter_empty=100,
        )
        m, y_true, y_pred, mu_log, std_log, fields = evaluate_fm(
            model, test_loader, test_ds, device,
            args.config, args.fm_steps, n_samples=args.n_samples)
        m["method"] = f"FM {args.config}"
        slug    = f"fm_{args.config.lower()}{sfx}"
        if fields:
            from evaluation.structure import dump_fields
            dump_fields(OUT_DIR, slug, list(fields.keys()), np.stack(list(fields.values())))
        pred_df = test_ds._df[["scene_time_beijing", "station_name"]].copy()
        pred_df["chl_mg_m3"] = y_true
        pred_df["y_pred"]     = y_pred
        pred_df["y_pred_log"] = mu_log
        pred_df["sigma_log"]  = std_log
        pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
        print_table([m], title=f"Flow Matching {args.config} — Test Set")
        print(f"  CRPS(log1p)={m['CRPS_log1p']:.4f}  Cov90={m['Cov90_log1p']:.3f}")
        print(f"Saved: preds_{slug}.csv")
        return

    # Training
    train_loader, val_loader, test_loader, test_ds = _build_loaders(
        df, args.config, args.batch_size, args.num_workers,
        pin_memory=(device.type == "cuda"), filter_empty=100,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val, patience = float("inf"), 0
    # crash-resilient: warm-start from a prior (interrupted) run's best checkpoint so an OOM/kill
    # costs only the epochs since the last improvement, not the whole job. (fm already saves the best
    # to ckpt_path on each val improvement + restores it at the end; this just LOADS it on resume.)
    if not args.evaluate and ckpt_path.exists():
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f"[FM] RESUMED from checkpoint {ckpt_path.name}")
        except Exception as _e:
            print(f"[FM] checkpoint load failed ({_e}); starting fresh")
    print(f"\n{'Epoch':>5}  {'TrainLoss':>10}  {'ValLoss':>8}  {'Time(s)':>8}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimizer, device, args.config)
        vl = run_epoch(model, val_loader,   None,      device, args.config)
        scheduler.step()

        improved = vl < best_val
        if improved:
            best_val = vl
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
            mark = " *"
        else:
            patience += 1
            mark = ""

        print(f"{epoch:5d}  {tr:10.5f}  {vl:8.5f}  {time.time()-t0:8.1f}{mark}")
        if patience >= args.patience:
            print(f"  Early stopping at epoch {epoch}.")
            break

    # Final evaluation
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    m, y_true, y_pred, mu_log, std_log, fields = evaluate_fm(
        model, test_loader, test_ds, device,
        args.config, args.fm_steps, n_samples=args.n_samples)
    m["method"] = f"FM {args.config}"

    slug    = f"fm_{args.config.lower()}{sfx}"
    if fields:
        from evaluation.structure import dump_fields
        dump_fields(OUT_DIR, slug, list(fields.keys()), np.stack(list(fields.values())))
    pred_df = test_ds._df[["scene_time_beijing", "station_name"]].copy()
    pred_df["chl_mg_m3"] = y_true
    pred_df["y_pred"]     = y_pred
    pred_df["y_pred_log"] = mu_log
    pred_df["sigma_log"]  = std_log
    pred_df.to_csv(OUT_DIR / f"preds_{slug}.csv", index=False)
    print_table([m], title=f"Flow Matching {args.config} — Test Set")
    print(f"  CRPS(log1p)={m['CRPS_log1p']:.4f}  Cov90={m['Cov90_log1p']:.3f}")
    print(f"Saved: preds_{slug}.csv  |  checkpoint: {ckpt_path.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",      default="C2",  choices=["C2", "C3", "C4"])
    p.add_argument("--epochs",      default=100,   type=int)
    p.add_argument("--batch-size",  default=32,    type=int)   # fills idle VRAM
    p.add_argument("--lr",          default=1e-4,  type=float)
    p.add_argument("--patience",    default=15,    type=int)
    p.add_argument("--width",       default=32,    type=int,
                   help="VelocityUNet channel width multiplier (default 32).")
    p.add_argument("--fm-steps",    default=20,    type=int,
                   help="Euler ODE steps for inference (default 20).")
    p.add_argument("--n-samples",   default=4,     type=int,   # median needs few; sigma from conformal
                   help="Euler samples per test point for CRPS / Coverage (default 10).")
    p.add_argument("--num-workers", default=2,     type=int)
    p.add_argument("--seed",        default=1,     type=int)
    p.add_argument("--evaluate",    action="store_true",
                   help="Evaluate only (requires existing checkpoint).")
    main(p.parse_args())
