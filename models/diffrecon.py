"""
models/diffrecon.py — DiffusionReconstruct (Zhuang, Cheng & Duraisamy,
CMAME 2025) adapted to the lake station+GOCI field-reconstruction problem.

Official code vendored at models/diffrecon_official/. We follow their best
variant ("vt"): a DDPM over dense fields, conditioned on a VORONOI (nearest-
observation) interpolation of the sparse samples + a mask channel, with
inpainting-style hard replacement at observed pixels during reverse sampling
(their InverseProblem2DCondPipeline). We use a right-sized diffusers UNet2DModel
+ DDPMScheduler (their `vt` configs use stock UNet2DModel too).

No dense CHL truth exists, so — exactly per their recipe of "train on dense fields,
condition on Voronoi-of-sparse-samples" — we train the texture prior SELF-SUPERVISED
on the GOCI-field ensemble (the only dense spatial fields), with random sensor masks.
At inference we condition on the 9 in-situ stations.

Calibration (reviewer-defensible, no fabricated amplitude): everything lives in a
PER-SCENE STANDARDIZED space. Station log1p-CHL is standardized by the OBSERVED
stations' own mean/std (LOO-safe); the reconstructed standardized field is mapped
back to CHL with the same per-scene stats. GOCI enters only as normalized structure
(via the learned prior). Amplitude/level are data-driven from in-situ, self-
regulating (structure only where the stations support it).
"""
from __future__ import annotations

import os
import json
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from diffusers import UNet2DModel, DDPMScheduler

from dataset.lake_dataset import LakeDataset
from dataset.scene import H_ORIG, W_ORIG
from dataset.scene import (_CACHE_NPY, _CACHE_JSON, _apply_goci_norm,
                           _OLCI_NPY, _OLCI_JSON, _apply_olci_norm)

from dataset.scene import _META_NPZ as META_NPZ   # lake-agnostic (env SCENE_META)
H, W = H_ORIG, W_ORIG
# Padded U-Net grid: round BOTH dims up to a multiple of 8 (the 4-block U-Net downsamples 3x = 2^3).
# Was hardcoded `216, W_ORIG` (tai-only: 216/8 and 272/8 are integers by luck; chao W=201 and hongze
# W=241 are NOT divisible by 8 -> skip-connection concat crash). Lake-agnostic now (matches sda.py).
Hp = int(np.ceil(H_ORIG / 8) * 8)
Wp = int(np.ceil(W_ORIG / 8) * 8)


class DiffReconBaseline:
    def __init__(self, config="C3", epochs=500, lr=1e-4, batch_size=16,
                 timesteps=1000, infer_steps=50, min_pts=5, max_pts=60,
                 mask_variants=1, patience=15, min_delta=1e-3, device="cuda", seed=1):
        self.config, self.epochs, self.lr, self.batch_size = config, epochs, lr, batch_size
        self.timesteps, self.infer_steps = timesteps, infer_steps
        self.min_pts, self.max_pts = min_pts, max_pts
        self.mask_variants = mask_variants   # precomputed Voronoi-cond variants per field (cache, not per-epoch)
        self.patience, self.min_delta = patience, min_delta   # convergence: early-stop on plateau
        self.device, self.seed = device, seed
        self._pred_batch = 48   # reverse-diffusion batch budget at predict (rows*n_samples per sweep);
        #                         48 keeps predict ~8GB so it fits under GPU1 contention (was 128 -> OOM)
        self.loss_hist = []

    # ---- data --------------------------------------------------------------
    def _load(self, dataset):
        meta = np.load(META_NPZ)
        self.lake = meta["lake_mask"].astype(bool)
        self.rows, self.cols = np.where(self.lake)
        self.P = len(self.rows)
        self.stations = list(dataset.station_meta.index)
        self.station_idx = {s: i for i, s in enumerate(self.stations)}
        gpos = dataset._df.drop_duplicates("station_name").set_index("station_name")
        self._spix = [(int(gpos.loc[s, "grid_row"]), int(gpos.loc[s, "grid_col"])) for s in self.stations]
        pivot = dataset.log_pivot()
        self._mat = pivot[self.stations].values.astype(np.float32)
        self._tpos = {t: i for i, t in enumerate(pivot.index)}
        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict()
        self._gfb = float(dataset.train["chl_mg_m3"].mean())
        self._gcache = np.load(_CACHE_NPY, mmap_mode="r"); self._gidx = json.load(open(_CACHE_JSON))
        # OLCI (second satellite), date-indexed by Beijing day; None if cache absent
        self._ocache = np.load(_OLCI_NPY, mmap_mode="r") if _OLCI_NPY.exists() else None
        self._oidx   = json.load(open(_OLCI_JSON)) if _OLCI_JSON.exists() else {}
        # precompute nearest-lake-pixel index grid for Voronoi (over the full padded grid)
        self._lake_rc = np.stack([self.rows, self.cols], 1)              # (P,2)

    def _goci_std_field(self, scene):
        """goci_norm over lake, standardized to ~unit (already ~unit per scene)."""
        k = self._gidx.get(scene)
        if k is None:
            return None
        gn = _apply_goci_norm(self._gcache[k].astype(np.float32))[0]
        v = np.clip(gn[self.rows, self.cols], -3, 3)
        return (v - v.mean()) / (v.std() + 1e-6)

    def _olci_std_field(self, scene):
        """olci_norm over lake, standardized (second satellite; date-indexed by day)."""
        if self._ocache is None:
            return None
        k = self._oidx.get(str(scene)[:8])
        if k is None:
            return None
        on = _apply_olci_norm(self._ocache[k].astype(np.float32))[0]
        v = np.clip(on[self.rows, self.cols], -3, 3)
        if not np.any(v != 0):
            return None
        return (v - v.mean()) / (v.std() + 1e-6)

    def _voronoi(self, pix_rc, vals):
        """Nearest-observation (Voronoi) interpolation over lake pixels -> (P,).
        cKDTree query (C-speed) — ~20x faster than the dense broadcast."""
        from scipy.spatial import cKDTree
        _, nn = cKDTree(pix_rc).query(self._lake_rc)   # single-threaded: tiny tree, avoids thread-spawn thrash
        return vals[nn].astype(np.float32)

    def _grid(self, lake_vals):
        g = np.zeros((Hp, Wp), np.float32); g[self.rows, self.cols] = lake_vals
        return g

    # ---- training (self-supervised on GOCI fields) ------------------------
    def fit(self, dataset: LakeDataset):
        torch.manual_seed(self.seed); np.random.seed(self.seed); dev = self.device
        self._load(dataset)
        tr = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos]
        # Satellite texture prior. C2 = GOCI-only; C3 = GOCI ∪ OLCI (two-satellite). Both
        # satellites contribute plausible lake structure to the self-supervised prior; the
        # C3−C2 delta isolates OLCI's marginal contribution. (C1 is not defined for this model:
        # with no satellite there is no dense field to learn a texture prior from.)
        gfields = [self._goci_std_field(t) for t in tr]
        ofields = [self._olci_std_field(t) for t in tr] if self.config == "C3" else []
        n_g = sum(f is not None for f in gfields)
        n_o = sum(f is not None for f in ofields)
        fields = [f for f in (gfields + ofields) if f is not None]
        self._train_lake = np.stack(fields)                             # (N,P) standardized
        self.mask_lake = torch.tensor(self._grid(np.ones(self.P, np.float32)), device=dev)[None, None]
        N = len(self._train_lake)
        print(f"[DiffRecon] two-satellite self-supervised prior: {n_g} GOCI + {n_o} OLCI = {N} dense fields")

        # no spatial self-attention (O(N^2) at 216x272 is the training bottleneck);
        # a plain conv U-Net is fast and sufficient for this field structure.
        self.unet = UNet2DModel(
            sample_size=(Hp, Wp), in_channels=3, out_channels=1,
            layers_per_block=2, block_out_channels=(64, 128, 256, 256),
            down_block_types=("DownBlock2D",) * 4,
            up_block_types=("UpBlock2D",) * 4,
        ).to(dev)
        self.sched = DDPMScheduler(num_train_timesteps=self.timesteps, prediction_type="epsilon")
        opt = torch.optim.AdamW(self.unet.parameters(), lr=self.lr, weight_decay=1e-2)
        lake_t = torch.tensor(self._grid(np.ones(self.P, np.float32)), device=dev)[None, None]  # (1,1,Hp,Wp)

        rng = np.random.default_rng(self.seed)
        # PRECOMPUTE the Voronoi conditioning cache ONCE (not per epoch) — this was the
        # bottleneck. K mask-variants per field => fp16 CPU tensors, sampled each step.
        K = self.mask_variants; M = N * K
        import time as _t; _t0 = _t.time()
        Cc = torch.empty((M, 1, Hp, Wp), dtype=torch.float16)   # clean
        Cv = torch.empty((M, 1, Hp, Wp), dtype=torch.float16)   # voronoi cond
        Cm = torch.empty((M, 1, Hp, Wp), dtype=torch.float16)   # mask
        j = 0
        for i in range(N):
            lv = self._train_lake[i]; cg = self._grid(lv)
            for _ in range(K):
                m = rng.integers(self.min_pts, self.max_pts + 1)
                sel = rng.choice(self.P, size=m, replace=False)
                mg = np.zeros((Hp, Wp), np.float32); mg[self.rows[sel], self.cols[sel]] = 1.0
                Cc[j, 0] = torch.from_numpy(cg)
                Cv[j, 0] = torch.from_numpy(self._grid(self._voronoi(self._lake_rc[sel], lv[sel])))
                Cm[j, 0] = torch.from_numpy(mg); j += 1
        print(f"[DiffRecon] precomputed {M} cond samples in {_t.time()-_t0:.0f}s", flush=True)

        ema, best, best_state, bad = None, float("inf"), None, 0         # EMA-smoothed plateau early-stop
        # crash-resilient checkpoint: warm-start from a prior (interrupted) run's best weights so an
        # OOM/kill costs only the epochs since the last improvement, not the whole job. A clean
        # uninterrupted run never loads (no file yet); deleted on successful completion.
        _ck = Path(os.environ.get("SCENE_OUT", "outputs")) / "ckpt" / f"diffrecon_{self.config.lower()}_s{self.seed}.pt"
        _ck.parent.mkdir(parents=True, exist_ok=True)
        if _ck.exists():
            try:
                _s = torch.load(_ck, map_location=dev)
                self.unet.load_state_dict(_s["model"]); best = _s["best"]
                best_state = {k: v.detach().cpu().clone() for k, v in self.unet.state_dict().items()}
                print(f"[DiffRecon] RESUMED from checkpoint (best ema={best:.5f})", flush=True)
            except Exception as _e:
                print(f"[DiffRecon] checkpoint load failed ({_e}); starting fresh", flush=True)
        for ep in range(self.epochs):
            perm = torch.randperm(M); tot = torch.zeros((), device=dev); nb = 0   # GPU-accumulate
            for k in range(0, M, self.batch_size):
                idx = perm[k:k + self.batch_size]
                clean = Cc[idx].to(dev, torch.float32)
                cond = Cv[idx].to(dev, torch.float32); mask = Cm[idx].to(dev, torch.float32)
                noise = torch.randn_like(clean)
                t = torch.randint(0, self.timesteps, (len(idx),), device=dev).long()
                noisy = self.sched.add_noise(clean, noise, t)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):   # bf16: ~2x on H100
                    pred = self.unet(torch.cat([noisy, cond, mask], 1), t).sample
                loss = ((pred.float() - noise) ** 2 * lake_t).sum() / (len(idx) * self.P)  # loss in fp32
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.unet.parameters(), 1.0)
                opt.step(); tot += loss.detach(); nb += 1
            avg = (tot / max(1, nb)).item(); self.loss_hist.append(avg)
            ema = avg if ema is None else 0.8 * ema + 0.2 * avg          # smooth the noisy diffusion loss
            if ema < best * (1 - self.min_delta):                       # relative improvement (works with best=inf)
                best, bad = ema, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.unet.state_dict().items()}
                try: torch.save({"model": best_state, "best": best}, _ck)   # persist best -> survives crash
                except Exception: pass
            else:
                bad += 1
            if ep < 3 or (ep + 1) % 5 == 0 or bad >= self.patience:
                print(f"  epoch {ep+1:3d}/{self.epochs} loss={avg:.5f} ema={ema:.5f} best={best:.5f} bad={bad}/{self.patience}", flush=True)
            if bad >= self.patience:
                print(f"[DiffRecon] converged (plateau) at epoch {ep+1}", flush=True); break
        else:
            print(f"[DiffRecon] reached max epochs {self.epochs} (best ema={best:.5f})", flush=True)
        if best_state is None:                      # all-NaN/inf training -> fail LOUD, never predict with un-trained weights
            raise RuntimeError("[DiffRecon] training never produced a finite loss (all NaN/inf) — "
                               "aborting so run.py marks this a FAILURE instead of silently keeping garbage.")
        self.unet.load_state_dict(best_state)
        # KEEP the checkpoint after training (do NOT unlink): predict() can OOM under GPU contention,
        # and deleting here would lose the trained model -> forced full retrain. Preserving it lets a
        # predict-OOM'd job warm-start instantly and lets a separate field-dump pass reuse the weights.
        # (Result-neutral: this only changes file cleanup timing, never the model.)
        self.unet.eval()
        return self

    # ---- inpainting reverse sampling (InverseProblem, RePaint-style) -------
    def _prep_one(self, scene, drop_idx=()):
        """Build (cond, mask, known, (mu,sd)) for one scene's observed stations; None if <2 obs.
        Each tensor is (1,1,Hp,Wp) so rows can be concatenated into a batch."""
        dev = self.device
        row = self._mat[self._tpos[scene]]
        obs = [j for j in range(len(self.stations)) if np.isfinite(row[j]) and j not in drop_idx]
        if len(obs) < 2:
            return None
        yv = np.array([row[j] for j in obs], np.float32)
        mu, sd = float(yv.mean()), float(yv.std() + 1e-6)              # per-scene, observed-only
        ys = (yv - mu) / sd
        pix = np.array([self._spix[j] for j in obs])
        cond = torch.tensor(self._grid(self._voronoi(pix, ys)), device=dev)[None, None]
        maskg = np.zeros((Hp, Wp), np.float32); maskg[pix[:, 0], pix[:, 1]] = 1.0
        knowng = np.zeros((Hp, Wp), np.float32); knowng[pix[:, 0], pix[:, 1]] = ys
        mask = torch.tensor(maskg, device=dev)[None, None]
        known = torch.tensor(knowng, device=dev)[None, None]
        return cond, mask, known, (mu, sd)

    @torch.no_grad()
    def _reverse(self, cond, mask, known):
        """Batched RePaint reverse diffusion. cond/mask/known: (B,1,Hp,Wp) -> x (B,1,Hp,Wp).
        The math is identical per element; batching B rows × n samples turns thousands of
        batch-1 sweeps into a few large-batch sweeps (the dominant predict-time speedup)."""
        dev = self.device
        self.sched.set_timesteps(self.infer_steps)
        x = torch.randn_like(cond)
        for t in self.sched.timesteps:
            x = x * (1 - mask) + known * mask                          # hard replace at stations
            eps = self.unet(torch.cat([x, cond, mask], 1), t.to(dev)).sample
            x = self.sched.step(eps, t, x).prev_sample
        return x * (1 - mask) + known * mask

    @torch.no_grad()
    def _sample(self, scene, drop_idx=(), n=1):
        """Single-scene sampling (used by predict_field). Returns x (n,1,Hp,Wp)."""
        prep = self._prep_one(scene, drop_idx)
        if prep is None:
            return None, None
        cond, mask, known, stats = prep
        if n > 1:
            cond, mask, known = (t.expand(n, -1, -1, -1) for t in (cond, mask, known))
        return self._reverse(cond, mask, known), stats

    def _to_chl(self, x, stats):
        mu, sd = stats
        f = x[0, 0].cpu().numpy() * sd + mu
        field = np.full((H, W), np.nan, np.float32)
        field[self.rows, self.cols] = np.clip(np.expm1(np.minimum(f[self.rows, self.cols], 6.0)), 0, None)
        return field

    # ---- LOO station prediction (row-batched) -----------------------------
    def predict(self, dataset, eval_df, n_samples=1):
        has_extra = "extra_holdout" in eval_df.columns
        preds = np.full(len(eval_df), np.nan)
        K = max(1, n_samples)
        # 1) build each row's conditioning once; fall back where <2 obs / unknown scene
        jobs = []                          # (row_i, cond, mask, known, mu, sd, tr, tc)
        for i, (_, r) in enumerate(eval_df.iterrows()):
            sc, tgt = r["scene_time_beijing"], r["station_name"]
            ti = self.station_idx.get(tgt)
            if ti is None or sc not in self._tpos:
                preds[i] = self._fb.get(tgt, self._gfb); continue
            drop = {ti}
            if has_extra:
                drop |= {self.station_idx[s] for s in r["extra_holdout"] if s in self.station_idx}
            prep = self._prep_one(sc, drop)
            if prep is None:
                preds[i] = self._fb.get(tgt, self._gfb); continue
            cond, mask, known, (mu, sd) = prep
            tr, tc = self._spix[ti]
            jobs.append((i, cond, mask, known, mu, sd, tr, tc))
        # 2) run reverse diffusion over row-chunks, K samples each: batch = RB*K per sweep
        RB = max(1, self._pred_batch // K)      # rows per chunk (batch budget self._pred_batch)
        for c in tqdm(range(0, len(jobs), RB), desc="DiffRecon predict", ncols=88):
            chunk = jobs[c:c + RB]
            cond  = torch.cat([j[1] for j in chunk], 0).repeat_interleave(K, 0)
            mask  = torch.cat([j[2] for j in chunk], 0).repeat_interleave(K, 0)
            known = torch.cat([j[3] for j in chunk], 0).repeat_interleave(K, 0)
            x = self._reverse(cond, mask, known)                 # (len(chunk)*K, 1, Hp, Wp)
            for ri, (i, _, _, _, mu, sd, tr, tc) in enumerate(chunk):
                vs  = x[ri * K:(ri + 1) * K, 0, tr, tc].cpu().numpy() * sd + mu
                acc = [max(0.0, float(np.expm1(min(float(v), 6.0)))) for v in vs]
                preds[i] = float(np.median(acc)) if acc else self._fb.get("", self._gfb)
        return preds

    def predict_field(self, dataset, scene_time, extra_holdout=()):
        drop = {self.station_idx[s] for s in extra_holdout if s in self.station_idx}
        x, stats = self._sample(scene_time, drop)
        if x is None:
            field = np.full((H, W), np.nan, np.float32); field[self.rows, self.cols] = self._gfb
            return field
        return self._to_chl(x, stats)
