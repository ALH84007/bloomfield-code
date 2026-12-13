"""scripts/run_perceiver_official.py
Perceiver IO field reconstruction using the OFFICIAL vendored PerceiverIO core
(models/perceiver.py). Query = target station (lat_n, lon_n); Huber
at station pixel (LOO). Replaces the from-scratch perceiver_field.py.

  python scripts/run_perceiver_official.py --config C1 [--epochs 40]
"""
import argparse, sys, time, random
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset.scene import SceneDataset
from models.perceiver import PerceiverBaseline
from evaluation.metrics import compute_metrics, print_table
from evaluation.structure import dump_fields

from dataset.scene import _DATA_ROOT as DATA, _META_NPZ as META   # lake-agnostic (env)
OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs"))); CK = OUT / "ckpts"; CK.mkdir(exist_ok=True)


def _coord_grids():
    d = np.load(META); lat = d["lat"].astype(np.float32); lon = d["lon"].astype(np.float32)
    lat_n = (lat - lat.min()) / (lat.max() - lat.min() + 1e-9)
    lon_n = (lon - lon.min()) / (lon.max() - lon.min() + 1e-9)
    return torch.from_numpy(lat_n), torch.from_numpy(lon_n)


def _query(rc, lat_n, lon_n):
    rc = rc.cpu()
    r = rc[:, 0].clamp(max=lat_n.shape[0] - 1); c = rc[:, 1].clamp(max=lat_n.shape[1] - 1)
    return torch.stack([lat_n[r, c], lon_n[r, c]], dim=1).unsqueeze(1)   # (B,1,2)


def loaders(df, cfg, bs, nw):
    def ds(sp): return SceneDataset(df[df.split == sp].reset_index(drop=True),
                                         config=cfg, full_df=df if cfg == "C4" else None)
    from dataset.scene import loader_kwargs
    kw = loader_kwargs(bs, nw)
    return (DataLoader(ds("train"), shuffle=True,  **kw),
            DataLoader(ds("val"),  shuffle=False, **kw),
            DataLoader(ds("test"), shuffle=False, **kw))


def run_epoch(model, ld, opt, dev, lat_n, lon_n, acc=1):
    tr = opt is not None; model.train(tr); tot = torch.zeros((), device=dev); n = 0   # GPU-accumulate
    if tr: opt.zero_grad()
    with torch.set_grad_enabled(tr):
        for bi, (X, y, rc, w) in enumerate(ld):
            X, y, rc, w = X.to(dev), y.to(dev), rc.to(dev), w.to(dev)
            q = _query(rc, lat_n, lon_n).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pred = model(X, q)[:, 0, 0]
                loss = (w * F.huber_loss(pred, y, reduction="none", delta=1.0)).mean()
            if tr:
                (loss / acc).backward()
                if (bi + 1) % acc == 0 or bi + 1 == len(ld):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
            tot += loss.detach() * len(y); n += len(y)
    return (tot / max(n, 1)).item()


@torch.no_grad()
def evalu(model, ld, dev, dft, lat_n, lon_n):
    model.eval(); ps = []
    for X, y, rc, w in ld:
        X, rc = X.to(dev), rc.to(dev)
        q = _query(rc, lat_n, lon_n).to(dev)
        ps.extend(np.expm1(model(X, q)[:, 0, 0].float().cpu().numpy()).tolist())
    pdf = dft[["scene_time_beijing", "station_name", "chl_mg_m3"]].copy()
    pdf["y_pred"] = np.clip(ps, 0, None)
    return compute_metrics(pdf["chl_mg_m3"].values, pdf["y_pred"].values), pdf


@torch.no_grad()
def dump_field(model, ld, dft, dev, lat_n, lon_n, out, slug, n=150):
    """Dense-field dump for the coord-query Perceiver: query EVERY lake-mask pixel (chunked),
    scatter to (H,W) in CHL space (expm1) to match the GNN predict_field dumps, so struct_axes
    scores its Sobel-gradient corr vs both satellites. Opt-in (SCENE_DUMP_FIELDS=1), never fatal."""
    if os.environ.get("SCENE_DUMP_FIELDS") != "1":
        return
    try:
        d = np.load(META); mask = d["lake_mask"].astype(bool); H, W = mask.shape
        rows, cols = np.where(mask)
        qc = torch.stack([lat_n[rows, cols], lon_n[rows, cols]], dim=1).to(dev)   # (P,2) raw-norm coords
        P = qc.shape[0]
        model.eval()
        scenes = dft["scene_time_beijing"].astype(str).tolist()
        seen, row = {}, 0
        for X, y, rc, w in ld:
            if len(seen) >= n:
                break
            X = X.to(dev)
            for b in range(X.shape[0]):
                sc = scenes[row] if row < len(scenes) else None
                row += 1
                if sc is None or sc in seen or len(seen) >= n:
                    continue
                xb = X[b:b + 1]                                   # (1,C,H,W)
                parts = []
                for s in range(0, P, 4096):                       # chunk queries to bound decoder memory
                    q = qc[s:s + 4096].unsqueeze(0)              # (1,m,2)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        parts.append(model(xb, q)[0, :, 0].float().cpu().numpy())
                vals = np.expm1(np.clip(np.concatenate(parts), None, 9.0))
                f = np.full((H, W), np.nan, np.float32); f[rows, cols] = vals
                seen[sc] = f
        if seen:
            dump_fields(out, slug, list(seen.keys()), np.stack(list(seen.values())))
            print(f"[structure] dumped {len(seen)} perceiver fields for {slug}", flush=True)
    except Exception as e:
        print(f"[structure] perceiver field dump skipped ({type(e).__name__}: {e}); run unaffected.")


def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lat_n, lon_n = _coord_grids()
    df = pd.read_csv(DATA / "split_index.csv"); df["chl_mg_m3"] = df["chl_value"] * 1000.0
    n_in = SceneDataset.N_CH[a.config]
    model = PerceiverBaseline(n_in=n_in).to(dev)
    print(f"Perceiver(official) {a.config} params={model.n_params():,} device={dev}")
    tr, va, te = loaders(df, a.config, a.batch_size, a.num_workers)
    ck = CK / f"perceiver_off_{a.config.lower()}{'_s'+str(a.seed)}.pt"
    slug = {"C1": "perceiver_c1", "C2": "perceiver_c2_g0p50", "C3": "perceiver_c3_g0p50",
            "C4": "perceiver_c4_g0p50"}[a.config] + f"_s{a.seed}"
    dft = df[df.split == "test"].reset_index(drop=True)

    # --evaluate: load ckpt, skip training, evaluate + dense-field dump (no retraining).
    if a.evaluate and ck.exists():
        model.load_state_dict(torch.load(ck, map_location=dev))
        met, pdf = evalu(model, te, dev, dft, lat_n, lon_n); met["method"] = f"Perceiver-off {a.config}"
        dump_field(model, te, dft, dev, lat_n, lon_n, OUT, slug)
        pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
        print_table([met], title=f"Perceiver IO {a.config} — Test (--evaluate)")
        return

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.01)
    best = float("inf"); pc = 0   # seed in ckpt: avoid concurrent multi-seed corruption
    for ep in range(1, a.epochs + 1):
        t = time.time(); trl = run_epoch(model, tr, opt, dev, lat_n, lon_n, a.accum_steps)
        vl = run_epoch(model, va, None, dev, lat_n, lon_n); sch.step()
        imp = vl < best
        if imp: best = vl; pc = 0; torch.save(model.state_dict(), ck)
        else: pc += 1
        print(f"{ep:3d} tr={trl:.4f} val={vl:.4f} {time.time()-t:.0f}s{' *' if imp else ''}")
        if pc >= a.patience: print(f"early stop @ {ep}"); break
    model.load_state_dict(torch.load(ck, map_location=dev))
    met, pdf = evalu(model, te, dev, dft, lat_n, lon_n); met["method"] = f"Perceiver-off {a.config}"
    dump_field(model, te, dft, dev, lat_n, lon_n, OUT, slug)
    pdf.to_csv(OUT / f"preds_{slug}.csv", index=False)
    print_table([met], title=f"Perceiver IO (official core) {a.config} — Test")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="C1", choices=["C1", "C2", "C3", "C4"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)   # fills idle VRAM; eff-batch 32 (accum=1)
    p.add_argument("--accum-steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--evaluate", action="store_true",
                   help="Load the existing checkpoint and evaluate/dump only (no training).")
    main(p.parse_args())
