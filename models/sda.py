"""
models/sda.py — Score-based Data Assimilation (SDA, Rozet & Louppe,
NeurIPS'23) adapted to the lake station+GOCI field-reconstruction problem.

Official code vendored at models/sda_official/ (ScoreUNet / VPSDE / GaussianScore).
We do NOT reinvent: we reuse SDA's VPSDE prior + GaussianScore posterior sampling
and only supply the problem-specific pieces.

Design (forced by the fact that we have NO dense CHL ground truth — the only dense
field is goci_norm, whose structure is real but absolute value is noise):

  1. PRIOR  p(f):  a VP-SDE score model trained on dense "pseudo-CHL" fields
       f = a·goci_norm + b   (global affine a,b fit so station log1p-CHL ≈ a·goci+b),
       i.e. the prior learns *plausible lake spatial structure at CHL scale*.
       Fields are standardized to ~unit variance for the SDE.
  2. POSTERIOR  p(f | stations):  at inference, assimilate the 9 (LOO: 8) station
       values as a Gaussian inverse problem  y = A(f) + noise, where A samples the
       field at station pixels. SDA's GaussianScore wraps the prior score → we SAMPLE
       (not average) the posterior → range-preserving, structured, station-calibrated.

Config follows the C1–C4 contract; SDA is inherently a C3 fusion method (needs both
the GOCI field for the prior/structure and the stations for assimilation).
"""
from __future__ import annotations

import os
import json
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from dataset.scene import (_CACHE_NPY, _CACHE_JSON, _apply_goci_norm,
                           _OLCI_NPY, _OLCI_JSON, _apply_olci_norm)
from models.sda_official.score import VPSDE, ScoreUNet, GaussianScore

from dataset.scene import _META_NPZ as META_NPZ   # lake-agnostic (env SCENE_META)
H, W = H_ORIG, W_ORIG
Hp = int(np.ceil(H_ORIG / 8) * 8)   # padded to a multiple of 8 for the 3-depth UNet
Wp = int(np.ceil(W_ORIG / 8) * 8)


class SDABaseline:
    def __init__(self, config="C3", epochs=400, lr=2e-4, batch_size=16,
                 steps=48, zeta=None, obs_std=0.1, patience=15, min_delta=1e-3,
                 device="cuda", seed=1):
        self.config, self.epochs, self.lr, self.batch_size = config, epochs, lr, batch_size
        self.steps, self.obs_std, self.device, self.seed = steps, obs_std, device, seed
        self.patience, self.min_delta = patience, min_delta   # convergence: early-stop on plateau
        self.zeta = zeta
        self.loss_hist = []

    # ---- geometry / data ---------------------------------------------------
    def _load(self, dataset):
        meta = np.load(META_NPZ)
        self.lake = meta["lake_mask"].astype(bool)
        self.rows, self.cols = np.where(self.lake)
        self.stations = list(dataset.station_meta.index)
        self.station_idx = {s: i for i, s in enumerate(self.stations)}
        gpos = dataset._df.drop_duplicates("station_name").set_index("station_name")
        self._spix = [(int(gpos.loc[s, "grid_row"]), int(gpos.loc[s, "grid_col"])) for s in self.stations]
        pivot = dataset.log_pivot()
        self._mat = pivot[self.stations].values.astype(np.float32)     # (T,9) log1p CHL
        self._tpos = {t: i for i, t in enumerate(pivot.index)}
        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._gfb = float(dataset.train["chl_mg_m3"].mean())
        self._gcache = np.load(_CACHE_NPY, mmap_mode="r"); self._gidx = json.load(open(_CACHE_JSON))
        self._ocache = np.load(_OLCI_NPY, mmap_mode="r") if _OLCI_NPY.exists() else None
        self._oidx   = json.load(open(_OLCI_JSON)) if _OLCI_JSON.exists() else {}

    def _goci_field(self, scene):
        k = self._gidx.get(scene)
        if k is None:
            return None
        return _apply_goci_norm(self._gcache[k].astype(np.float32))[0]    # (H,W) goci_norm

    def _olci_field(self, scene):
        """OLCI structure (second satellite), date-indexed by Beijing day scene[:8]."""
        if self._ocache is None:
            return None
        k = self._oidx.get(str(scene)[:8])
        if k is None:
            return None
        return _apply_olci_norm(self._ocache[k].astype(np.float32))[0]    # (H,W) olci_norm

    def _pseudo_field(self, scene):
        """Dense pseudo-CHL field a·goci_norm+b over the lake (log1p CHL scale)."""
        gn = self._goci_field(scene)
        if gn is None:
            return None
        f = np.full((H, W), np.nan, np.float32)
        f[self.rows, self.cols] = self.a * np.clip(gn[self.rows, self.cols], -3, 3) + self.b
        return f

    def _to_grid(self, f_lake_vals):
        g = np.zeros((Hp, Wp), np.float32)
        g[self.rows, self.cols] = f_lake_vals
        return g

    # ---- fit (global affine + prior SDE) ----------------------------------
    def fit(self, dataset: LakeDataset):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self._load(dataset)
        dev = self.device

        # v2 (per-scene standardized structure prior — NOT the v1 global affine, which
        # washed GOCI structure into a flat prior). The SDE learns a UNIT-VARIANCE
        # zero-mean structure prior on goci_norm; absolute level/amplitude is supplied
        # per-scene by the observed stations at assimilation time.
        self.fmu, self.fsd = 0.0, 1.0
        tr = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos]
        print("[SDA v2] per-scene standardized goci_norm structure prior (no global affine)")

        # lake mask on padded grid (as a fixed context channel helps the net)
        self.mask_g = torch.tensor(self._to_grid(np.ones(len(self.rows), np.float32)), device=dev)[None, None]

        # build per-scene standardized structure fields (unit variance). Two-satellite
        # (equal treatment): the prior learns from BOTH GOCI and OLCI dense structure
        # fields identically — this is what makes C3 two-satellite.
        def _std_struct(fn):
            v = np.clip(fn[self.rows, self.cols], -3, 3)
            if not np.any(v != 0):
                return None
            v = (v - v.mean()) / (v.std() + 1e-6)
            return self._to_grid(v.astype(np.float32))

        # C2 = GOCI-only structure prior; C3 = GOCI + OLCI (two-satellite). The C3-C2 delta
        # isolates OLCI's contribution to the learned structure prior.
        train_fields, n_g, n_o = [], 0, 0
        for t in tr:
            gn = self._goci_field(t)
            if gn is not None:
                s = _std_struct(gn)
                if s is not None:
                    train_fields.append(s); n_g += 1
            if self.config == "C3":
                on = self._olci_field(t)
                if on is not None:
                    s = _std_struct(on)
                    if s is not None:
                        train_fields.append(s); n_o += 1
        X = torch.tensor(np.stack(train_fields))[:, None]                # (N,1,Hp,Wp)
        print(f"[SDA] two-satellite prior: {n_g} GOCI + {n_o} OLCI = {X.shape[0]} standardized structure fields")

        # SDA prior: VP-SDE over a 1-channel field, context = lake mask (1ch)
        net = ScoreUNet(channels=1, context=1, hidden_channels=(32, 64, 128),
                        hidden_blocks=(2, 2, 2), spatial=2).to(dev)
        self.sde = VPSDE(net, shape=(1, Hp, Wp)).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        ctx = self.mask_g[0]                                             # (1,Hp,Wp)
        n = X.shape[0]; nb = (n + self.batch_size - 1) // self.batch_size
        best, best_state, bad = float("inf"), None, 0                    # early-stop on plateau
        # crash-resilient checkpoint (see diffrecon): warm-start from a prior run's best on resume.
        _ck = Path(os.environ.get("SCENE_OUT", "outputs")) / "ckpt" / f"sda_{self.config.lower()}_s{self.seed}.pt"
        _ck.parent.mkdir(parents=True, exist_ok=True)
        if _ck.exists():
            try:
                _s = torch.load(_ck, map_location=dev)
                net.load_state_dict(_s["model"]); best = _s["best"]
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                print(f"[SDA] RESUMED from checkpoint (best={best:.5f})", flush=True)
            except Exception as _e:
                print(f"[SDA] checkpoint load failed ({_e}); starting fresh", flush=True)
        for ep in range(self.epochs):
            perm = torch.randperm(n); tot = torch.zeros((), device=dev)   # GPU-accumulate
            for k in range(0, n, self.batch_size):
                idx = perm[k:k + self.batch_size]
                xb = X[idx].to(dev)
                cb = ctx.expand(xb.shape[0], -1, -1, -1)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):   # bf16: ~2x on H100
                    loss = self.sde.loss(xb, cb)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); tot += loss.detach()
            avg = (tot / nb).item(); self.loss_hist.append(avg)
            if avg < best * (1 - self.min_delta):                       # relative improvement (works with best=inf)
                best, bad = avg, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                try: torch.save({"model": best_state, "best": best}, _ck)   # persist best -> survives crash
                except Exception: pass
            else:
                bad += 1
            if ep < 3 or (ep + 1) % 5 == 0 or bad >= self.patience:
                print(f"  epoch {ep+1:3d}/{self.epochs} loss={avg:.5f} best={best:.5f} bad={bad}/{self.patience}", flush=True)
            if bad >= self.patience:
                print(f"[SDA] converged (plateau) at epoch {ep+1}", flush=True); break
        else:
            print(f"[SDA] reached max epochs {self.epochs} (best={best:.5f}); consider more epochs if still improving", flush=True)
        if best_state is None:                      # all-NaN/inf training -> fail LOUD, never predict with un-trained weights
            raise RuntimeError("[SDA] training never produced a finite loss (all NaN/inf) — "
                               "aborting so run.py marks this a FAILURE instead of silently keeping garbage.")
        net.load_state_dict(best_state)
        # KEEP checkpoint (do NOT unlink): predict() can OOM under contention; preserving the trained
        # weights lets a predict-OOM'd job warm-start instead of retraining. Result-neutral (cleanup only).
        self.sde.eval()
        return self

    # ---- posterior sampling for one scene ---------------------------------
    def _assimilate(self, scene, drop_idx=(), n=1):
        """Sample posterior field (standardized, padded grid) given observed stations.
        n draws are taken as one batch (VPSDE.sample supports a leading batch shape), so
        n posterior samples cost one reverse-SDE sweep instead of n. Returns (n,1,Hp,Wp)."""
        dev = self.device
        row = self._mat[self._tpos[scene]]
        obs = [j for j in range(len(self.stations)) if np.isfinite(row[j]) and j not in drop_idx]
        if not obs:
            return None, obs
        # v2: PER-SCENE standardization from the OBSERVED stations (LOO-safe) — supplies
        # the absolute level/amplitude the unit-variance structure prior lacks.
        yj_np = np.array([row[j] for j in obs], np.float32)
        mu_s, sd_s = float(yj_np.mean()), float(yj_np.std() + 1e-6)
        pix = torch.tensor([self._spix[j] for j in obs], device=dev)           # (m,2)
        y_std = torch.tensor((yj_np - mu_s) / sd_s, device=dev, dtype=torch.float32)

        def A(x):                       # x: (..., 1, Hp, Wp) unit-variance structure
            return x[..., 0, pix[:, 0], pix[:, 1]]

        post = GaussianScore(y_std, A, std=self.obs_std / sd_s, sde=self.sde,
                             gamma=1e-2).to(dev)
        post_sde = VPSDE(_CtxEps(post, self.mask_g[0]), shape=(1, Hp, Wp)).to(dev)
        with torch.no_grad():
            x = post_sde.sample((n,), steps=self.steps)                        # (n,1,Hp,Wp)
        return x, (mu_s, sd_s)

    def _field_from_sample(self, x, stats):
        mu_s, sd_s = stats
        f = x[0, 0].cpu().numpy() * sd_s + mu_s                                # log1p CHL, padded (per-scene)
        field = np.full((H, W), np.nan, np.float32)
        field[self.rows, self.cols] = np.clip(np.expm1(np.minimum(f[self.rows, self.cols], 6.0)), 0, None)
        return field

    # ---- LOO station prediction (single posterior sample) -----------------
    def predict(self, dataset, eval_df, n_samples=1):
        has_extra = "extra_holdout" in eval_df.columns
        preds = np.full(len(eval_df), np.nan)
        # group by scene to reuse posterior draws where holdout set matches
        for i, (_, r) in enumerate(tqdm(list(eval_df.iterrows()), total=len(eval_df),
                                        desc="SDA assimilate", ncols=88)):
            sc, tgt = r["scene_time_beijing"], r["station_name"]
            ti = self.station_idx.get(tgt)
            if ti is None or sc not in self._tpos:
                preds[i] = self._fb.get(tgt, self._gfb); continue
            drop = {ti}
            if has_extra:
                drop |= {self.station_idx[s] for s in r["extra_holdout"] if s in self.station_idx}
            x, stats = self._assimilate(sc, drop, n=n_samples)           # all n samples in one batch
            if x is None:
                preds[i] = self._fb.get(tgt, self._gfb); continue
            pr, pc = self._spix[ti]
            vs  = x[:, 0, pr, pc].cpu().numpy() * stats[1] + stats[0]     # (n,) per-scene destandardize
            acc = [max(0.0, float(np.expm1(min(float(v), 6.0)))) for v in vs]
            preds[i] = float(np.median(acc)) if acc else self._fb.get(tgt, self._gfb)
        return preds

    def predict_field(self, dataset, scene_time, extra_holdout=()):
        drop = {self.station_idx[s] for s in extra_holdout if s in self.station_idx}
        x, stats = self._assimilate(scene_time, drop)
        if x is None:
            field = np.full((H, W), np.nan, np.float32); field[self.rows, self.cols] = self._gfb
            return field
        return self._field_from_sample(x, stats)


class _CtxEps(torch.nn.Module):
    """Bind a fixed context (lake mask) to the posterior score's eps signature."""
    def __init__(self, post, ctx):
        super().__init__(); self.post = post; self.register_buffer("ctx", ctx)

    def forward(self, x, t, c=None):
        # inject the fixed lake-mask context so the prior ScoreUNet receives its context channel
        return self.post(x, t, self.ctx)
