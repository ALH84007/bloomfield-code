"""
models/imputeformer.py
FAITHFUL ImputeFormer (Nie et al., KDD'24 — Low Rankness-Induced Transformers for
Generalizable Spatiotemporal Imputation) using the OFFICIAL ImputeFormerModel
vendored in models/imputeformer_official/ (from tongnie/ImputeFormer, on tsl).

lake adaptation: num_nodes=9 stations, windows=T scenes, input_dim=1 (log1p CHL).
x=(B,T,9,1), mask=observed. Train: random target masking (self-supervised),
MAE on masked. LOO eval: mask target station's WHOLE column over the window
(strict no-self-history, C1-C3 fairness), read the imputation.
"""
from __future__ import annotations

import numpy as np
import torch

from dataset.lake_dataset import LakeDataset
from models.imputeformer_official.imputeformer_model import ImputeFormerModel


class ImputeFormerBaseline:
    def __init__(self, window=12, epochs=80, lr=1e-3, batch=16, device="cuda", seed=1):
        self.window, self.epochs, self.lr, self.batch = window, epochs, lr, batch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.seed = seed

    def fit(self, dataset: LakeDataset):
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed); dev = self.device
        self.stations = list(dataset.station_meta.index); self.station_idx = {s: i for i, s in enumerate(self.stations)}
        n = len(self.stations)
        self._fb = dataset.train.groupby("station_name")["chl_mg_m3"].mean().to_dict(); self._gfb = float(dataset.train["chl_mg_m3"].mean())
        pivot = dataset.log_pivot(); self._pivot = pivot; self._tpos = {t: i for i, t in enumerate(pivot.index)}
        mat = pivot[self.stations].values.astype(np.float32); self._mat = mat
        obs = mat[~np.isnan(mat)]; self._mu, self._sd = float(obs.mean()), float(obs.std() + 1e-6)
        tr_times = [t for t in dataset.train["scene_time_beijing"].unique() if t in self._tpos]
        rows = sorted(self._tpos[t] for t in tr_times); h = self.window
        starts = [r for r in rows if r + h <= len(pivot.index)]
        n_iv = max(1, int(0.15 * len(starts))); tr_st, iv_st = starts[:-n_iv], starts[-n_iv:]
        print(f"[ImputeFormer] windows={len(starts)} T={h} nodes={n} device={dev}")

        self.net = ImputeFormerModel(num_nodes=n, input_dim=1, output_dim=1, windows=h,
                                     input_embedding_dim=24, learnable_embedding_dim=80,
                                     num_layers=3, num_temporal_heads=4, dim_proj=8).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        def _win(s):
            w = mat[s:s + h]; m = np.isfinite(w).astype(np.float32)
            v = np.nan_to_num((w - self._mu) / self._sd)
            return v.astype(np.float32), m

        def _iv_mae():
            self.net.eval(); errs = []
            with torch.no_grad():
                for k in range(0, len(iv_st), 32):
                    ch = iv_st[k:k + 32]; V = []; M = []; MM = []; tg = []
                    for s in ch:
                        v, m = _win(s); M.append(m)
                        oi = np.where(m[-1] > 0)[0]
                        if len(oi) == 0: tg.append(-1); V.append(v); MM.append(m.copy()); continue
                        t = int(rng.choice(oi)); tg.append(t)
                        # strict whole-column LOO (match eval): hide target's full column
                        vv = v.copy(); mm = m.copy(); vv[:, t] = 0.0; mm[:, t] = 0.0
                        V.append(vv); MM.append(mm)
                    x = torch.from_numpy(np.stack(V)[..., None]).to(dev); msk = torch.from_numpy(np.stack(MM)[..., None]).to(dev)
                    out = self.net(x, None, msk)[..., 0]
                    for b, s in enumerate(ch):
                        if tg[b] < 0: continue
                        truth = mat[s + h - 1, tg[b]]
                        pred = float(out[b, -1, tg[b]].cpu()) * self._sd + self._mu
                        errs.append(abs(np.expm1(max(0.0, pred)) - np.expm1(truth)))
            self.net.train(); return float(np.mean(errs)) if errs else float("inf")

        best, best_state, pc, patience = float("inf"), None, 0, 8
        for ep in range(self.epochs):
            rng.shuffle(tr_st); tot = torch.zeros((), device=dev); nb = 0
            for k in range(0, len(tr_st), self.batch):
                ch = tr_st[k:k + self.batch]; V = []; M = []; MM = []
                for s in ch:
                    v, m = _win(s); V.append(v); M.append(m)
                    mm = m.copy()
                    # random target masking: hide ~30% of observed
                    obsij = np.argwhere(m > 0)
                    if len(obsij):
                        hide = obsij[rng.choice(len(obsij), max(1, int(0.3 * len(obsij))), replace=False)]
                        mm[hide[:, 0], hide[:, 1]] = 0.0
                    MM.append(mm)
                x = torch.from_numpy(np.stack(V)[..., None]).to(dev)
                m_in = torch.from_numpy(np.stack(MM)[..., None]).to(dev)
                m_tot = torch.from_numpy(np.stack(M)[..., None]).to(dev)
                tgt_m = (m_tot - m_in).clamp(min=0)                     # entries hidden as targets
                out = self.net(x, None, m_in)
                loss = (torch.nn.functional.huber_loss(out, x, reduction="none", delta=1.0) * tgt_m).sum() / tgt_m.sum().clamp(min=1)   # unified Huber δ=1 (was L1)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.detach(); nb += 1
            ivm = _iv_mae()
            if ivm < best: best, best_state, pc = ivm, {k2: v.detach().cpu().clone() for k2, v in self.net.state_dict().items()}, 0
            else: pc += 1
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  epoch {ep+1:3d}/{self.epochs} loss={(tot/max(nb,1)).item():.4f} iv_MAE={ivm:.3f} best={best:.3f}")
            if pc >= patience: print(f"  early stop @ {ep+1}"); break
        if best_state: self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, dataset, eval_df, batch=32):
        h = self.window; dev = self.device
        has_extra = "extra_holdout" in eval_df.columns
        preds = np.full(len(eval_df), np.nan); todo = []
        for i, (_, r) in enumerate(eval_df.iterrows()):
            sc, t = r["scene_time_beijing"], r["station_name"]; ti = self.station_idx.get(t)
            if ti is None or sc not in self._tpos: preds[i] = self._fb.get(t, self._gfb); continue
            end = self._tpos[sc]; s = end - h + 1
            if s < 0: preds[i] = self._fb.get(t, self._gfb); continue
            drop = {ti}
            if has_extra: drop |= {self.station_idx[x] for x in r["extra_holdout"] if x in self.station_idx}
            todo.append((i, s, ti, drop))
        for k in range(0, len(todo), batch):
            ch = todo[k:k + batch]; V = []; MM = []
            for (_, s, ti, drop) in ch:
                w = self._mat[s:s + h]; m = np.isfinite(w).astype(np.float32)
                v = np.nan_to_num((w - self._mu) / self._sd)
                # strict LOO (C1-C3 fairness): mask target's WHOLE column across the
                # window -> no self-history; ImputeFormer imputes it purely from other
                # stations. Matches CSDI (csdi.py:92-94) and the whole-column
                # masking used by every other temporal baseline.
                for dd in drop: m[:, dd] = 0.0; v[:, dd] = 0.0
                V.append(v.astype(np.float32)); MM.append(m)
            x = torch.from_numpy(np.stack(V)[..., None]).to(dev); msk = torch.from_numpy(np.stack(MM)[..., None]).to(dev)
            out = self.net(x, None, msk)[..., 0].cpu().numpy()          # (B,T,n)
            for b, (i, s, ti, drop) in enumerate(ch):
                preds[i] = max(0.0, float(np.expm1(out[b, -1, ti] * self._sd + self._mu)))
        for i in range(len(eval_df)):
            if np.isnan(preds[i]): preds[i] = self._gfb
        return preds
