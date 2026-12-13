"""eval_input_replacement.py -- Lake Tai C2 input replacement: GOCI L2 CHL vs corrected GOCI-II MCI (29/65).
C1 (station-only, submitted preds) is included as the reference row.

1. Leaderboard metrics with the paper's own code: paper/eval_protocol_v2.run() is imported unchanged; only
   its ROOT/OUT paths are redirected to eval_root/ (symlinks to the arms' preds + the original
   climatology reference) and eval/. Groups: <model>_c2goci (re-run), <model>_c2mci, <model>_c2sub
   (the submitted preds, reproducibility check).
2. Paired MCI - GOCI differences on identical test rows: Value skill, r_struct^anom, BSS; scene-block
   bootstrap 2000 (seed 0); per-seed values.
3. Satellite coverage: share of test station rows whose station pixel is valid in each arm's cache.
4. Auxiliary S_both (original definition, references = original GOCI L2 + Sentinel-3 caches; per-model
   PERM_SEED=0 derangement; median over scenes, mean over seeds). MCI fields that follow a different
   structure are NOT penalised by interpretation here -- the column is a diagnostic only.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from _paths import CODE, INPUTS, RUNS

import numpy as np
import pandas as pd
from scipy.stats import norm

E = RUNS / "mci/experiment"
R = INPUTS
ORIG = INPUTS / "predictions/submitted/tai"
EV = E / "eval"
ER = E / "eval_root/tai"
MODELS = {"ignnk": "ignnk_c2", "mmgn": "mmgn_c2"}
SEEDS = (1, 2, 3)
NBOOT = 2000


def link_preds():
    ER.mkdir(parents=True, exist_ok=True)
    EV.mkdir(exist_ok=True)
    for f in ORIG.glob("preds_climate_mean*.csv"):
        (ER / f.name).unlink(missing_ok=True); os.symlink(f, ER / f.name)
    for slug in ("ignnk_c1", "mmgn_c1"):
        for s in SEEDS:
            f = ORIG / f"preds_{slug}_s{s}.csv"
            if f.exists():
                q = ER / f"preds_{slug}sub_s{s}.csv"; q.unlink(missing_ok=True); os.symlink(f, q)
    for m, slug in MODELS.items():
        for s in SEEDS:
            for tag, src in (("goci", INPUTS / "mci/out_goci/tai"), ("mci", INPUTS / "mci/out_mci/tai"), ("sub", ORIG)):
                f = src / f"preds_{slug}_s{s}.csv"
                if f.exists():
                    q = ER / f"preds_{slug}{tag}_s{s}.csv"
                    q.unlink(missing_ok=True); os.symlink(f, q)


def load_ep():
    spec = importlib.util.spec_from_file_location("ep", Path(__file__).with_name("eval_protocol_v2.py"))
    ep = importlib.util.module_from_spec(spec); spec.loader.exec_module(ep)
    ep.ROOT, ep.OUT = E / "eval_root", EV
    return ep


def per_row(ep, files, clim_by_stn, clim_glob, rate_by_stn, rate_glob):
    """Rows of one model group exactly as eval_protocol_v2.run scores them (seed-mean if several files)."""
    w = ep._load_group(list(files))
    w = w.sort_values(["scene_time_beijing", "station_name"]).reset_index(drop=True)
    yt, mu = np.log1p(w["_t"].values), np.log1p(w["mu_raw"].values)
    sig = ep.sigma_crossfit(yt - mu, w["scene_time_beijing"].values)
    p = 1.0 - norm.cdf((np.log1p(ep.THETA) - mu) / sig)
    clim = np.log1p(np.array([clim_by_stn.get(s, clim_glob) for s in w.station_name], float))
    return w[["scene_time_beijing", "station_name"]].assign(yt=yt, mu=mu, p=p, clim=clim,
                                                             ev=(w["_t"].values >= ep.THETA).astype(float))


def metrics(ep, d, rmse_ref, bs_ref, ix=None):
    d = d if ix is None else d.iloc[ix]
    ok = np.isfinite(d.clim.values)
    return dict(value=1 - np.sqrt(np.mean((d.yt - d.mu) ** 2)) / rmse_ref,
                bss=1 - np.mean((d.p - d.ev) ** 2) / bs_ref,
                rstruct=ep.r_struct_anom(d.scene_time_beijing.values[ok], (d.yt - d.clim).values[ok],
                                         (d.mu - d.clim).values[ok]))


def _validity_flags(rows):
    """Per test row: station pixel valid in GOCI / MCI cache; scene has any valid lake pixel in each."""
    out = rows[["scene_time_beijing", "station_name"]].copy()
    sp = pd.read_csv(INPUTS / "data/submitted/tai/split_index.csv")
    sp["scene_time_beijing"] = sp.scene_time_beijing.astype(str)
    out = out.merge(sp[["scene_time_beijing", "station_name", "grid_row", "grid_col"]].drop_duplicates(
        ["scene_time_beijing", "station_name"]), on=["scene_time_beijing", "station_name"], how="left")
    for tag, root in (("goci", INPUTS / "data/submitted/tai"), ("mci", E / "data_mci_29_65/tai")):
        c = np.load(root / "goci_cache.npy", mmap_mode="r"); idx = json.load(open(root / "goci_scenes.json"))
        lake = np.load(root / "goci/full/lake_meta_taihu.npz")["lake_mask"].astype(bool)
        anyv = {sc: bool((c[idx[sc], 1][lake] > 0.5).any()) for sc in out.scene_time_beijing.unique() if sc in idx}
        out[f"{tag}_px_valid"] = [bool(c[idx[sc], 1, int(r), int(k)] > 0.5) if sc in idx else False
                                  for sc, r, k in zip(out.scene_time_beijing, out.grid_row, out.grid_col)]
        out[f"{tag}_scene_any"] = out.scene_time_beijing.map(anyv).fillna(False).astype(bool)
    return out


SUBSETS = {
    "B_operational_all_rows": lambda f: np.ones(len(f), bool),
    "A_matched_station_px_both_valid": lambda f: (f.goci_px_valid & f.mci_px_valid).values,
    "A_matched_scene_both_any_valid": lambda f: (f.goci_scene_any & f.mci_scene_any).values,
    "neither_station_px_valid": lambda f: (~f.goci_px_valid & ~f.mci_px_valid).values,
    "goci_only_station_px_valid": lambda f: (f.goci_px_valid & ~f.mci_px_valid).values,
    "mci_only_station_px_valid": lambda f: (~f.goci_px_valid & f.mci_px_valid).values,
}


def paired(ep):
    clim_by_stn, rate_by_stn, clim_glob, rate_glob = ep.training_reference("tai")
    key = ["scene_time_beijing", "station_name"]
    cw = ep._load_group(sorted(ER.glob("preds_climate_mean*.csv")))
    cw["scene_time_beijing"] = cw.scene_time_beijing.astype(str)
    cw = cw.assign(yc=np.log1p(cw["_t"].values), muc=np.log1p(cw["mu_raw"].values),
                   pref=[rate_by_stn.get(s, rate_glob) for s in cw.station_name])[key + ["yc", "muc", "pref"]]
    rows, seeds_rows, manifests = [], [], []
    for m, slug in MODELS.items():
        files = {tag: [ER / f"preds_{slug}{tag}_s{s}.csv" for s in SEEDS
                       if (ER / f"preds_{slug}{tag}_s{s}.csv").exists()] for tag in ("goci", "mci")}
        if not files["goci"] or not files["mci"]:
            continue
        A = per_row(ep, files["goci"], clim_by_stn, clim_glob, rate_by_stn, rate_glob)
        B = per_row(ep, files["mci"], clim_by_stn, clim_glob, rate_by_stn, rate_glob)
        for d in (A, B):
            d["scene_time_beijing"] = d.scene_time_beijing.astype(str)
        common = A[key].merge(B[key], on=key).merge(cw[key], on=key)
        A, B, CL = (common.merge(x, on=key) for x in (A, B, cw))
        flags = _validity_flags(common)
        man = common.copy()
        for k, fn in SUBSETS.items():
            man[k] = fn(flags)
        man.assign(model=m).to_csv(EV / f"paired_test_manifest_{m}.csv", index=False)
        per_seed = {tag: [common.merge(per_row(ep, [f], clim_by_stn, clim_glob, rate_by_stn, rate_glob), on=key)
                          for f in files[tag]] for tag in files}
        for sub, fn in SUBSETS.items():
            msk = fn(flags)
            if msk.sum() < 50:
                rows.append(dict(model=m, subset=sub, metric="n/a", n_rows=int(msk.sum()))); continue
            a, b, cl = A[msk].reset_index(drop=True), B[msk].reset_index(drop=True), CL[msk].reset_index(drop=True)
            rmse_ref = lambda ix: float(np.sqrt(np.mean((cl.yc.values[ix] - cl.muc.values[ix]) ** 2)))
            bs_ref = lambda ix: float(np.mean((cl.pref.values[ix] - (np.expm1(cl.yc.values[ix]) >= ep.THETA)) ** 2))
            allix = np.arange(len(a))
            for tag, lst in per_seed.items():
                for f, d in zip(files[tag], lst):
                    dd = d[msk].reset_index(drop=True)
                    seeds_rows.append(dict(model=m, subset=sub, arm=tag, seed=int(f.stem[-1]), n=len(dd),
                                           **metrics(ep, dd, rmse_ref(allix), bs_ref(allix))))
            scenes = a.scene_time_beijing.values
            us = np.unique(scenes); pos = {s: np.flatnonzero(scenes == s) for s in us}
            rng = np.random.default_rng(0)
            reps = {k: [] for k in ("value", "bss", "rstruct")}
            for _ in range(NBOOT):
                ix = np.concatenate([pos[s] for s in rng.choice(us, len(us))])
                rr, bb = rmse_ref(ix), bs_ref(ix)
                ma, mb = metrics(ep, a, rr, bb, ix), metrics(ep, b, rr, bb, ix)
                for k in reps:
                    reps[k].append(mb[k] - ma[k])
            pa, pb = metrics(ep, a, rmse_ref(allix), bs_ref(allix)), metrics(ep, b, rmse_ref(allix), bs_ref(allix))
            for k in reps:
                r = np.array(reps[k]); r = r[np.isfinite(r)]
                rows.append(dict(model=m, subset=sub, metric=k, goci=pa[k], mci=pb[k],
                                 delta_mci_minus_goci=pb[k] - pa[k],
                                 lo=np.percentile(r, 2.5) if r.size else np.nan,
                                 hi=np.percentile(r, 97.5) if r.size else np.nan,
                                 p_boot_le0=float((r <= 0).mean()) if r.size else np.nan,
                                 n_rows=len(a), n_scenes=len(us), n_stations=a.station_name.nunique()))
    return pd.DataFrame(rows), pd.DataFrame(seeds_rows)


def coverage():
    test = pd.read_csv(INPUTS / "data/submitted/tai/split_index.csv")
    test = test[test.split == "test"]
    out = []
    for tag, root in (("goci", INPUTS / "data/submitted/tai"), ("mci", E / "data_mci_29_65/tai")):
        c = np.load(root / "goci_cache.npy", mmap_mode="r"); idx = json.load(open(root / "goci_scenes.json"))
        v = [bool(c[idx[s], 1, r, k] > 0.5) if s in idx else False
             for s, r, k in zip(test.scene_time_beijing.astype(str), test.grid_row, test.grid_col)]
        sc = test.scene_time_beijing.astype(str).unique()
        lake = np.load(root / "goci/full/lake_meta_taihu.npz")["lake_mask"].astype(bool)
        frac = [float((c[idx[s], 1][lake] > 0.5).mean()) if s in idx else 0.0 for s in sc]
        out.append(dict(arm=tag, test_rows=len(test), rows_station_pixel_valid=int(np.sum(v)),
                        share_rows_valid=float(np.mean(v)), test_scenes=len(sc),
                        scenes_any_valid=int(np.sum(np.array(frac) > 0)), mean_lake_valid_frac=float(np.mean(frac))))
    return pd.DataFrame(out)


def sboth():
    """Original S_both on each arm's dumps (references: original GOCI L2 + S3 caches)."""
    sys.path.insert(0, str(Path(__file__).parent))
    import sat_avg_baseline as sab  # noqa: E402  (verbatim copies of the paper's metric functions)
    os.environ["SCENE_DATA_ROOT"] = str(INPUTS / "data/submitted/tai")
    os.environ["SCENE_META"] = str(INPUTS / "data/submitted/tai/goci/full/lake_meta_taihu.npz")
    sys.path.insert(0, str(CODE))
    from dataset.scene import _apply_goci_norm, _apply_olci_norm  # noqa: E402
    D = INPUTS / "data/submitted/tai"
    gc = np.load(D / "goci_cache.npy", mmap_mode="r"); gi = json.load(open(D / "goci_scenes.json"))
    oc = np.load(D / "olci_cache.npy", mmap_mode="r"); oi = json.load(open(D / "olci_dates.json"))
    lake = np.load(D / "goci/full/lake_meta_taihu.npz")["lake_mask"].astype(bool)
    def sat(s):
        g = gc[gi[s]].astype(np.float32); gz = _apply_goci_norm(g)[0]; gv = g[1] > 0.5
        o = oc[oi[s[:8]]].astype(np.float32) if s[:8] in oi else np.zeros_like(g)
        oz = _apply_olci_norm(o)[0]; ov = o[1] > 0.5
        return sab._sobel_mag(gz), gv, sab._sobel_mag(oz), ov
    rows, scene_mats = [], {}
    for m, slug in MODELS.items():
        for tag, src in (("goci", INPUTS / "mci/out_goci/tai"), ("mci", INPUTS / "mci/out_mci/tai"), ("sub", ORIG)):
            per = {k: [] for k in ("g", "o", "gp", "op")}
            persc = {k: [] for k in ("g", "o", "gp", "op")}
            for s in SEEDS:
                f = src / "fields" / f"{slug}_s{s}.npz"
                if not f.exists():
                    continue
                d = np.load(f, allow_pickle=True)
                sc = [str(x) for x in d["scenes"] if str(x) < "20250101" and str(x) in gi]
                F = dict(zip([str(x) for x in d["scenes"]], d["fields"]))
                n = len(sc); sh = np.random.default_rng(0).integers(1, n, size=n)
                perm = {x: sc[(i + int(sh[i])) % n] for i, x in enumerate(sc)}
                r = {k: {} for k in per}
                for x in sc:
                    fm = sab._sobel_mag(F[x]); ff = np.isfinite(F[x])
                    gm, gv, om, ov = sat(x); qg, qgv, qo, qov = sat(perm[x])
                    r["g"][x] = sab._corr_mags(fm, gm, lake & gv & ff); r["o"][x] = sab._corr_mags(fm, om, lake & ov & ff)
                    r["gp"][x] = sab._corr_mags(fm, qg, lake & qgv & ff); r["op"][x] = sab._corr_mags(fm, qo, lake & qov & ff)
                for k in per:
                    per[k].append(np.nanmedian(list(r[k].values()))); persc[k].append(r[k])
            if per["g"]:
                a = {k: float(np.nanmean(v)) for k, v in per.items()}
                rows.append(dict(model=m, arm=tag, n_seeds=len(per["g"]), n_scenes=len(persc["g"][0]), r_goci=a["g"],
                                 r_s3=a["o"], floor_goci=a["gp"], floor_s3=a["op"],
                                 exc_goci=a["g"] - a["gp"], exc_s3=a["o"] - a["op"],
                                 sboth=min(a["g"] - a["gp"], a["o"] - a["op"])))
                scene_mats[(m, tag)] = persc
    # paired scene-block bootstrap of MCI - GOCI on common dump scenes (floors held fixed, original rule)
    diffs = []
    for m in MODELS:
        if (m, "goci") not in scene_mats or (m, "mci") not in scene_mats:
            continue
        A, B = scene_mats[(m, "goci")], scene_mats[(m, "mci")]
        common = sorted(set.intersection(*[set(d) for d in A["g"] + B["g"]]))
        def mat(P, k):
            return np.array([[d.get(x, np.nan) for d in P[k]] for x in common])
        MA = {k: mat(A, k) for k in A}; MB = {k: mat(B, k) for k in B}
        agg = lambda M, ix: np.nanmean(np.nanmedian(M[ix], axis=0))
        allix = np.arange(len(common))
        def stats(M, ix):
            g, o = agg(M["g"], ix), agg(M["o"], ix)
            pg, po = agg(M["gp"], allix), agg(M["op"], allix)
            return dict(r_goci=g, r_s3=o, exc_goci=g - pg, exc_s3=o - po, sboth=min(g - pg, o - po))
        pa, pb = stats(MA, allix), stats(MB, allix)
        rng = np.random.default_rng(0)
        reps = []
        for _ in range(NBOOT):
            ix = rng.integers(0, len(common), len(common))
            a_, b_ = stats(MA, ix), stats(MB, ix)
            reps.append({k: b_[k] - a_[k] for k in a_})
        R_ = pd.DataFrame(reps)
        for k in pa:
            diffs.append(dict(model=m, metric=k, goci=pa[k], mci=pb[k], delta_mci_minus_goci=pb[k] - pa[k],
                              lo=R_[k].quantile(0.025), hi=R_[k].quantile(0.975), n_common_scenes=len(common),
                              note="GOCI agreement is self-referential for the GOCI arm (input = reference)"
                              if k in ("r_goci", "exc_goci") else ""))
    pd.DataFrame(diffs).to_csv(EV / "structure_paired_mci_minus_goci.csv", index=False)
    print(pd.DataFrame(diffs).round(4).to_string(index=False))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    link_preds()
    ep = load_ep()
    ratios = np.round(np.concatenate([np.arange(0.02, 0.20, 0.02), np.arange(0.20, 0.85, 0.05)]), 3)
    board, _ = ep.run(["tai"], 2000, ratios)        # same cost-loss grid as eval_protocol_v2 __main__
    board = board[board.model.str.match(r"^(ignnk|mmgn)_c2(goci|mci|sub)$|^(ignnk|mmgn)_c1sub$|^climate_mean$")]
    board.to_csv(EV / "leaderboard_c2_goci_vs_mci.csv", index=False)
    print(board[["model", "n_seeds", "n", "value_skill", "value_lo", "value_hi", "r_struct_anom", "BSS", "MSDR"]].round(4).to_string(index=False))
    pr, ps = paired(ep)
    pr.to_csv(EV / "paired_mci_minus_goci.csv", index=False); ps.to_csv(EV / "per_seed_metrics.csv", index=False)
    print(pr.round(4).to_string(index=False)); print(ps.round(4).to_string(index=False))
    cv = coverage(); cv.to_csv(EV / "satellite_coverage_test.csv", index=False); print(cv.round(4).to_string(index=False))
    sb = sboth(); sb.to_csv(EV / "sboth_aux.csv", index=False); print(sb.round(4).to_string(index=False))
    print("EVAL_DONE")
