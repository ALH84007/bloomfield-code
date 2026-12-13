"""d_diff_guidance.py -- Phase C/D for SDA and DiffRecon as a shared CPU/GPU work queue (atomic O_EXCL claims).

SHIPPED checkpoints (outputs/tai/ckpt/{sda,diffrecon}_c{2,3}_s{seed}.pt) are loaded, never trained or saved
(.fit() is deliberately NOT called: it would resume training).

Design (unchanged from the sequential version): first 60 fixed scenes; checkpoints sda C2 s1, sda C2 s2,
sda C3 s1, diffrecon C2 s1, diffrecon C3 s1; conditions
  SDA      : shipped(48 steps, obs_std 0.1, 0 corrections) | steps24 | steps96 | corr1 | obs0.03 | obs0.3 |
             obs1.0 | prior_only | shuffle (cyclic shift of context readings)
  DiffRecon: shipped(50 DDPM steps) | steps25 | steps100 | uncond (no cond/mask/known) | shuffle
n=4 draws per row (prediction = median, as shipped); each draw recorded.
Both models condition at inference ONLY on the context stations of the scene (no current-scene satellite).

Unit = (model, config, seed, cond, scene). Noise is drawn from a CPU torch.Generator seeded by the global row
index (identical for every condition of a row -> paired), so results do not depend on which device ran the unit
(the shipped code used device-side randn_like for DiffRecon and for SDA's Langevin corrector). TF32 disabled.
The VPSDE predictor/corrector loop and the RePaint loop below are line-by-line copies of
sda_official.score.VPSDE.sample and DiffReconBaseline._reverse with only the RNG source changed.
Outputs: results/diff_units/out/<uid>.{rows,field}.csv.gz ; merge with scripts/d_diff_merge.py.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import queue_util as QU  # noqa: E402

import numpy as np
import pandas as pd
import torch

from dataset.lake_dataset import LakeDataset
from models.sda import SDABaseline, _CtxEps
from models.sda_official.score import VPSDE, ScoreUNet, GaussianScore
from models.diffrecon import DiffReconBaseline
from diffusers import UNet2DModel, DDPMScheduler

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
N_SCENES = 60
NDRAW = 4
SMOKE = os.environ.get("GFA_SMOKE") == "1"
Q = C.RES / ("diff_units_smoke" if SMOKE else "diff_units")
(Q / "claims").mkdir(parents=True, exist_ok=True); (Q / "out").mkdir(parents=True, exist_ok=True)

CKPTS = (("sda", "C2", 1), ("sda", "C2", 2), ("sda", "C3", 1), ("diffrecon", "C2", 1), ("diffrecon", "C3", 1))
JOBS = {
    "sda": [("shipped", {}), ("steps24", dict(steps=24)), ("steps96", dict(steps=96)),
            ("corr1", dict(corrections=1)), ("obs0.03", dict(obs_std=0.03)), ("obs0.3", dict(obs_std=0.3)),
            ("obs1.0", dict(obs_std=1.0)), ("prior_only", dict(prior_only=True)), ("shuffle", dict(shuffle=True))],
    "diffrecon": [("shipped", {}), ("steps25", dict(steps=25)), ("steps100", dict(steps=100)),
                  ("uncond", dict(uncond=True)), ("shuffle", dict(shuffle=True))],
}
COST = {"sda": {"shipped": 48, "steps24": 24, "steps96": 96, "corr1": 96, "obs0.03": 48, "obs0.3": 48, "obs1.0": 48,
                "prior_only": 24, "shuffle": 48},
        "diffrecon": {"shipped": 100, "steps25": 50, "steps100": 200, "uncond": 100, "shuffle": 100}}


def scenes():
    return json.loads((Path(__file__).parent / "fixed_scenes.json").read_text())["scenes"][:N_SCENES]


def units():
    U = []
    for model, cfg, seed in CKPTS:
        for cname, _ in JOBS[model]:
            for sc in scenes():
                U.append(dict(model=model, config=cfg, seed=seed, cond=cname, scene=sc, cost=COST[model][cname],
                              uid=f"{model}_{cfg}_s{seed}_{cname}_{sc}"))
    # priority only (design unchanged): tier 0 = core mechanism conditions (shipped / prior_only / uncond / shuffle)
    # for all checkpoints, tier 1 = sampling/guidance-strength variants; whole conditions complete in turn.
    U.sort(key=lambda u: (gtier(u), u["model"], u["config"], u["seed"], u["cond"], u["scene"]))
    return U


def gtier(u):
    return 0 if u["cond"] in ("shipped", "prior_only", "uncond", "shuffle") else 1


def claim(uid):  # legacy (unused; queue_util.try_claim is used)
    if (Q / "out" / f"{uid}.done").exists():
        return False
    try:
        fd = os.open(Q / "claims" / f"{uid}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()} pid={os.getpid()} job={os.environ.get('SLURM_JOB_ID')}_"
                 f"{os.environ.get('SLURM_ARRAY_TASK_ID', '')} dev={dev} t={time.time():.0f}\n".encode())
    os.close(fd)
    return True


def load_sda(ds, config, seed):
    m = SDABaseline(config=config, seed=seed, device=dev); m._load(ds)
    m.mask_g = torch.tensor(m._to_grid(np.ones(len(m.rows), np.float32)), device=dev)[None, None]
    net = ScoreUNet(channels=1, context=1, hidden_channels=(32, 64, 128), hidden_blocks=(2, 2, 2), spatial=2).to(dev)
    from models.sda import Hp, Wp
    m.sde = VPSDE(net, shape=(1, Hp, Wp)).to(dev)
    net.load_state_dict(torch.load(C.ORIG_OUT / "ckpt" / f"sda_{config.lower()}_s{seed}.pt", map_location=dev)["model"])
    m.sde.eval()
    return m


def load_dr(ds, config, seed):
    from models.diffrecon import Hp, Wp
    m = DiffReconBaseline(config=config, seed=seed, device=dev); m._load(ds)
    m.unet = UNet2DModel(sample_size=(Hp, Wp), in_channels=3, out_channels=1, layers_per_block=2,
                         block_out_channels=(64, 128, 256, 256), down_block_types=("DownBlock2D",) * 4,
                         up_block_types=("UpBlock2D",) * 4).to(dev)
    m.unet.load_state_dict(torch.load(C.ORIG_OUT / "ckpt" / f"diffrecon_{config.lower()}_s{seed}.pt", map_location=dev)["model"])
    m.unet.eval(); m.sched = DDPMScheduler(num_train_timesteps=m.timesteps, prediction_type="epsilon")
    return m


def obs_for(m, scene, ti, shuffle=False):
    row = m._mat[m._tpos[scene]]
    obs = [j for j in range(len(m.stations)) if np.isfinite(row[j]) and j != ti]
    yv = np.array([row[j] for j in obs], np.float32)
    if shuffle and len(yv) >= 2:
        yv = np.roll(yv, 1)
    return obs, yv


class _Fix(torch.nn.Module):
    def __init__(self, eps, ctx):
        super().__init__(); self.e = eps; self.register_buffer("ctx", ctx)

    def forward(self, x, t, c=None):
        return self.e(x, t, self.ctx)


def vp_sample(sde, n, steps, corrections, gen, tau=1.0):
    """= VPSDE.sample (sda_official/score.py) with every randn drawn from the CPU generator `gen`."""
    x = torch.randn((n,) + tuple(sde.shape), generator=gen).to(dev)
    time_ = torch.linspace(1, 0, steps + 1).to(dev)
    dt = 1 / steps
    with torch.no_grad():
        for t in time_[:-1]:
            r = sde.mu(t - dt) / sde.mu(t)
            x = r * x + (sde.sigma(t - dt) - r * sde.sigma(t)) * sde.eps(x, t, None)
            for _ in range(corrections):
                z = torch.randn(x.shape, generator=gen).to(dev)
                eps = sde.eps(x, t - dt, None)
                delta = tau / eps.square().mean(dim=sde.dims, keepdim=True)
                x = x - (delta * eps + torch.sqrt(2 * delta) * z) * sde.sigma(t - dt)
    return x


def sda_draws(m, scene, ti, gen, steps=48, obs_std=0.1, corrections=0, prior_only=False, shuffle=False):
    obs, yv = obs_for(m, scene, ti, shuffle)
    if not obs:
        return None, None
    mu, sd = float(yv.mean()), float(yv.std() + 1e-6)
    pix = torch.tensor([m._spix[j] for j in obs], device=dev)
    y_std = torch.tensor((yv - mu) / sd, device=dev)
    if prior_only:
        sde = VPSDE(_Fix(m.sde.eps, m.mask_g[0]), shape=m.sde.shape).to(dev)
    else:
        post = GaussianScore(y_std, lambda x: x[..., 0, pix[:, 0], pix[:, 1]], std=obs_std / sd, sde=m.sde, gamma=1e-2).to(dev)
        sde = VPSDE(_CtxEps(post, m.mask_g[0]), shape=m.sde.shape).to(dev)
    return vp_sample(sde, NDRAW, steps, corrections, gen), (mu, sd)


@torch.no_grad()
def dr_draws(m, scene, ti, gen, steps=50, uncond=False, shuffle=False):
    obs, yv = obs_for(m, scene, ti, shuffle)
    if len(obs) < 2:
        return None, None
    mu, sd = float(yv.mean()), float(yv.std() + 1e-6)
    ys = (yv - mu) / sd
    pix = np.array([m._spix[j] for j in obs])
    cond = torch.tensor(m._grid(m._voronoi(pix, ys)), device=dev)[None, None]
    from models.diffrecon import Hp, Wp
    mk = np.zeros((Hp, Wp), np.float32); mk[pix[:, 0], pix[:, 1]] = 1
    kn = np.zeros((Hp, Wp), np.float32); kn[pix[:, 0], pix[:, 1]] = ys
    mask = torch.tensor(mk, device=dev)[None, None]; known = torch.tensor(kn, device=dev)[None, None]
    if uncond:
        cond = torch.zeros_like(cond); mask = torch.zeros_like(mask); known = torch.zeros_like(known)
    cond, mask, known = (t.expand(NDRAW, -1, -1, -1).contiguous() for t in (cond, mask, known))
    # = DiffReconBaseline._reverse with CPU-generator noise (initial x and DDPM step variance)
    m.sched.set_timesteps(steps)
    x = torch.randn(cond.shape, generator=gen).to(dev)
    for t in m.sched.timesteps:
        x = x * (1 - mask) + known * mask
        eps = m.unet(torch.cat([x, cond, mask], 1), t.to(dev)).sample
        x = m.sched.step(eps, t, x, generator=gen).prev_sample
    return x * (1 - mask) + known * mask, (mu, sd)


_M = {}


def model_for(ds, model, cfg, seed):
    k = (model, cfg, seed)
    if k not in _M:
        if len(_M) >= 3:
            _M.pop(next(iter(_M)))
        _M[k] = (load_sda if model == "sda" else load_dr)(ds, cfg, seed)
    return _M[k]


def run_unit(u, ds, te, sat, outdir=None):
    t0 = time.time()
    m = model_for(ds, u["model"], u["config"], u["seed"])
    kw = dict(JOBS[u["model"]])[u["cond"]]
    fn = sda_draws if u["model"] == "sda" else dr_draws
    rows, fld = [], []
    for i, r in te[te.scene_time_beijing.astype(str) == u["scene"]].iterrows():
        sc, tgt = str(r.scene_time_beijing), r.station_name
        ti = m.station_idx.get(tgt)
        if ti is None or sc not in m._tpos:
            continue
        gen = torch.Generator().manual_seed(int(i))            # i = global row index -> same noise in every cond
        x, st = fn(m, sc, ti, gen, **kw)
        if x is None:
            continue
        pr, pc = m._spix[ti]
        v = x[:, 0, pr, pc].float().cpu().numpy() * st[1] + st[0]
        rows.append(dict(model=u["model"], config=u["config"], seed=u["seed"], cond=u["cond"], row=int(i), scene=sc,
                         station=tgt, chl=float(r.chl_mg_m3), mu_s=st[0], sd_s=st[1], device=dev,
                         **{f"d{k}": float(v[k]) for k in range(NDRAW)}))
        if not fld:                                           # one field per scene (first LOO row), draw 0
            f = x[0, 0].float().cpu().numpy(); lake_z = f[m.rows, m.cols]
            chl = m._to_chl(x[:1], st) if u["model"] == "diffrecon" else m._field_from_sample(x[:1], st)
            fld.append(dict(model=u["model"], config=u["config"], seed=u["seed"], cond=u["cond"], scene=sc, device=dev,
                            lake_sd_std_space=float(lake_z.std()), lake_mean_std_space=float(lake_z.mean()),
                            frac_abs_gt3=float((np.abs(lake_z) > 3).mean()), **sat.scores(sc, chl)))
    od = outdir or (Q / "out"); o = od / u["uid"]
    QU.atomic_csv(pd.DataFrame(rows), f"{o}.rows.csv.gz")
    QU.atomic_csv(pd.DataFrame(fld), f"{o}.field.csv.gz")
    QU.atomic_text(od / f"{u['uid']}.done", f"{dev} {time.time() - t0:.0f}s rows={len(rows)}\n")   # LAST
    print(f"[{dev}] {u['uid']} rows={len(rows)} {time.time() - t0:.0f}s", flush=True)


def main():
    ds = LakeDataset()
    te = ds.test.copy(); te["chl_mg_m3"] = te["chl_value"] * 1000.0
    te = te[te.scene_time_beijing.astype(str).isin(scenes())].reset_index(drop=True)   # same row index as before
    sat = C.SatRef()
    U = units()
    QU.atomic_text(Q / "units.json", json.dumps(U))
    if SMOKE:   # 1 row of the first scene; SDA shipped + corr1, DiffRecon shipped
        te = te[te.scene_time_beijing.astype(str) == scenes()[0]].head(1)
        U = [u for u in U if u["scene"] == scenes()[0] and (u["model"], u["config"], u["seed"], u["cond"]) in
             {("sda", "C2", 1, "shipped"), ("sda", "C2", 1, "corr1"), ("diffrecon", "C2", 1, "shipped")}]
    if dev == "cuda" and not SMOKE:
        consistency_check(U, ds, te, sat)
    mt = os.environ.get("GFA_MAX_TIER")
    if mt is not None:
        U = [u for u in U if gtier(u) <= int(mt)]
    n = QU.drain(Q, U, lambda u: run_unit(u, ds, te, sat))
    print(f"guidance worker done: {n} units on {dev}", flush=True)


def consistency_check(U, ds, te, sat):
    """GPU only: recompute one CPU-finished unit per model (non-divergent condition 'shipped') into Q/check and
    compare draw-by-draw. Small deliberate duplicate for verification; corr1 is excluded because its draws can
    diverge (chaotic), where device rounding is amplified and no tolerance is meaningful."""
    cd = Q / "check"; cd.mkdir(exist_ok=True); rec = []
    for model in ("sda", "diffrecon"):
        c = [u for u in U if u["model"] == model and u["cond"] == "shipped" and QU.is_done(Q, u["uid"])
             and (Q / "out" / f"{u['uid']}.done").read_text().startswith("cpu")]
        if not c:
            continue
        u = c[0]; run_unit(u, ds, te, sat, outdir=cd)
        a = pd.read_csv(Q / "out" / f"{u['uid']}.rows.csv.gz"); b = pd.read_csv(cd / f"{u['uid']}.rows.csv.gz")
        dc = [f"d{k}" for k in range(NDRAW)]
        d = np.abs(a[dc].values - b[dc].values)
        rec.append(dict(uid=u["uid"], n=d.size, max_abs_dlog=float(d.max()), mean_abs_dlog=float(d.mean()),
                        median_abs_dlog=float(np.median(d))))
        print("consistency", rec[-1], flush=True)
    if rec:
        QU.atomic_csv(pd.DataFrame(rec), cd / "consistency_diff.csv")


if __name__ == "__main__":
    main()
