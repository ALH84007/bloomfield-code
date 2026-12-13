"""sat_avg_baseline.py -- training-free satellite-averaging baseline vs C3 field dumps (Uxs3).

Independent supplementary control for the SUBMITTED BloomField results. Read-only:
  * satellite inputs   = the exact C3 channels (goci_norm/goci_mask, olci_norm/olci_mask) built
                         by dataset/scene.py from the July-2026 caches (GOCI scene key, OLCI by
                         Beijing day = scene[:8], i.e. the original C3 pairing);
  * model fields       = outputs/<lake>/fields/*.npz (submitted dumps, never modified);
  * metric             = Sobel-magnitude Pearson, byte-identical to evaluation/structure.py and
                         paper/RECOMPUTE_rgrad.py (functions copied verbatim below);
  * station CHL labels = never read (split_index is used only to resolve scene IDs, as the
                         original RECOMPUTE_rgrad.py does).

Protocols (never mixed):
  A_orig    : per model, its own dump scene list and own PERM_SEED=0 derangement -> must reproduce
              paper/RECOMPUTE_rgrad.csv (reproduction check).
  A_common  : original metric/masks (each sensor scored on its own valid lake pixels, NaN->0 fill
              inside sobel), restricted to the common scene set; one derangement shared by all.
              Baselines are NaN outside their support, so their centre mask shrinks to that support.
  B_support : common-support comparison. Per scene one pixel set S = 3x3-eroded
              (lake & GOCI-valid & S3-valid & every method finite); every method is scored vs both
              sensors on exactly S, so no Sobel stencil touches a fill value. Floor support for
              sensor k = S_t & eroded(lake & valid_k(t')). Min 50 pixels (else NaN).

Usage:  python sat_avg_baseline.py <lake>        -> shards/<lake>_*.csv
"""
from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from _paths import CODE, INPUTS, RUNS

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion

REPO = CODE
BENCH = CODE
DATA = INPUTS / "data/submitted"
HERE = RUNS / "satellite_average"
SHARDS = HERE / "shards"

N_BOOT = 2000
BOOT_SEED = 0
PERM_SEED = 0
SCENE_MAX = "20250101"          # same window cut as RECOMPUTE_rgrad.py
MIN_PIX_A = 10                  # original threshold (structure.grad_corr)
MIN_PIX_B = 50                  # common-support protocol threshold
SEEDS = (1, 2, 3)

MAIN_MODELS = ["ignnk_c3", "mmgn_c3"]
EXT_SAME_SET = ["ggnet_c3"]                                   # shares the IGNNK/MMGN scenes
EXT_CNN = ["unet_c3_gcos0p00", "unet_c3_gcos0p50", "fno_c3", "fno_c3_gcos0p50"]
BASELINES = ["goci_only", "s3_only", "avg_overlap", "avg_union"]


# ---------------------------------------------------------------- metric (verbatim copies)
def _sobel_mag(f: np.ndarray) -> np.ndarray:
    """Byte-identical to evaluation.structure.sobel_mag."""
    from scipy.ndimage import sobel
    f = np.nan_to_num(f.astype(np.float32))
    gx = sobel(f, axis=1, mode="nearest")
    gy = sobel(f, axis=0, mode="nearest")
    m = np.hypot(gx, gy)
    m[~np.isfinite(m)] = 0.0
    return m


def _corr_mags(a_mag, b_mag, m, min_pix=MIN_PIX_A) -> float:
    if m.sum() < min_pix:
        return np.nan
    a, b = a_mag[m], b_mag[m]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _erode(m: np.ndarray) -> np.ndarray:
    return binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


# ---------------------------------------------------------------- aggregation (= RECOMPUTE)
def _agg(M: np.ndarray) -> float:
    """median over scenes, mean over seeds. M: (scenes, seeds)."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        meds = np.nanmedian(M, axis=0)
        return float(np.nanmean(meds)) if np.isfinite(meds).any() else np.nan


def _agg_boot(M: np.ndarray, idx: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.nanmedian(M[idx, :], axis=1), axis=1)


def _ci(x):
    x = x[np.isfinite(x)]
    return (np.nan, np.nan) if x.size == 0 else (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))


def summarise(rec: dict, idx: np.ndarray) -> tuple[dict, dict]:
    """rec: g,o,gp,op -> (scenes, seeds) arrays. Returns point row + bootstrap replicates."""
    G, O, PG, PO = rec["g"], rec["o"], rec["gp"], rec["op"]
    g, o, pg, po = _agg(G), _agg(O), _agg(PG), _agg(PO)
    row = dict(raw_goci=g, raw_s3=o, floor_goci=pg, floor_s3=po,
               exc_goci=g - pg, exc_s3=o - po, sboth=min(g - pg, o - po),
               n_scenes_goci=int(np.isfinite(G).any(1).sum()), n_scenes_s3=int(np.isfinite(O).any(1).sum()),
               n_seeds=G.shape[1])
    # per-seed Sboth (seed variability)
    per_seed = []
    for j in range(G.shape[1]):
        a = [_agg(X[:, [j]]) for X in (G, O, PG, PO)]
        per_seed.append(min(a[0] - a[2], a[1] - a[3]))
    row["sboth_seed_sd"] = float(np.nanstd(per_seed, ddof=1)) if G.shape[1] > 1 else np.nan
    row["sboth_per_seed"] = ";".join(f"{v:.4f}" for v in per_seed)
    bg, bo, bpg, bpo = (_agg_boot(X, idx) for X in (G, O, PG, PO))
    reps = dict(g=bg, o=bo,
                both_fixed=np.minimum(bg - pg, bo - po),          # original: floor held fixed
                both_rs=np.minimum(bg - bpg, bo - bpo))           # floor resampled with scenes
    for k, lab in (("g", "raw_goci"), ("o", "raw_s3"), ("both_fixed", "sboth"), ("both_rs", "sboth_floorrs")):
        row[f"{lab}_lo"], row[f"{lab}_hi"] = _ci(reps[k])
    return row, reps


# ---------------------------------------------------------------- per lake
def run_lake(lake: str):
    os.environ["SCENE_DATA_ROOT"] = str(DATA / lake)
    os.environ["SCENE_META"] = str(DATA / lake / "goci" / "full" / "lake_meta_taihu.npz")
    os.environ["SCENE_OUT"] = str(HERE / "shards" / f"_sceneout_{lake}")   # never the shared outputs dir
    sys.path.insert(0, str(BENCH))
    from evaluation.structure import satellite_fields_at, scene_index_map  # noqa: E402
    from dataset.scene import (SceneDataset, _DATA_ROOT, _apply_goci_norm,  # noqa: E402
                               _apply_olci_norm, _load_goci_channels_npz, H_ORIG, W_ORIG)

    lake_mask = np.load(os.environ["SCENE_META"])["lake_mask"].astype(bool)
    H, W = lake_mask.shape
    split = pd.read_csv(_DATA_ROOT / "split_index.csv").reset_index(drop=True)
    ds = SceneDataset(split, config="C3")
    s2i = scene_index_map(ds)
    npz_paths = ds._npz_paths

    def raw_goci(scene):
        if ds._goci_mmap is not None and scene in ds._goci_idx:
            return ds._goci_mmap[ds._goci_idx[scene]].astype(np.float32)
        if scene in npz_paths:
            return _load_goci_channels_npz(npz_paths[scene])
        return np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)

    def raw_olci(scene):
        day = str(scene)[:8]
        if ds._olci_mmap is not None and day in ds._olci_idx:
            return ds._olci_mmap[ds._olci_idx[day]].astype(np.float32)
        return np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)

    cache = {}

    def sat(scene):
        if scene in cache:
            return cache[scene]
        if s2i.get(scene) is None:
            cache[scene] = None
            return None
        g_raw, o_raw = raw_goci(scene), raw_olci(scene)
        gz = _apply_goci_norm(g_raw)[0][:H, :W]
        gv = (g_raw[1] > 0.5)[:H, :W]
        oz = _apply_olci_norm(o_raw)[0][:H, :W]
        ov = (o_raw[1] > 0.5)[:H, :W]
        p = dict(gz=gz, gv=gv, oz=oz, ov=ov, gz_mag=_sobel_mag(gz), oz_mag=_sobel_mag(oz),
                 gz_fin=np.isfinite(gz), oz_fin=np.isfinite(oz),
                 olci_day=str(scene)[:8], olci_found=str(scene)[:8] in ds._olci_idx)
        cache[scene] = p
        return p

    # fast path == satellite_fields_at (identical check to RECOMPUTE_rgrad.py)
    max_dev = 0.0
    for s in list(s2i)[:6]:
        ref = satellite_fields_at(ds, s2i[s])
        if ref is None:
            continue
        p = sat(s)
        rg, rgv, ro, rov = (a[:H, :W] for a in ref)
        max_dev = max(max_dev, float(np.abs(rg - p["gz"]).max()), float(np.abs(ro - p["oz"]).max()),
                      float(np.abs(rgv.astype(float) - p["gv"]).max()), float(np.abs(rov.astype(float) - p["ov"]).max()))
    assert max_dev < 1e-5, max_dev
    print(f"[{lake}] satellite fast path == satellite_fields_at (max dev {max_dev:.1e})", flush=True)

    # ---- field dumps (read-only)
    fdir = INPUTS / "predictions/submitted" / lake / "fields"
    dumps, order = {}, {}
    for m in MAIN_MODELS + EXT_SAME_SET + EXT_CNN:
        for sd in SEEDS:
            d = np.load(fdir / f"{m}_s{sd}.npz", allow_pickle=True)
            keys = [str(s) for s in d["scenes"]]
            dumps[(m, sd)] = dict(zip(keys, d["fields"]))
            order[(m, sd)] = keys

    def fld(m, sd, s):
        f = np.asarray(dumps[(m, sd)][s], dtype=np.float32)
        return f[:H, :W] if f.shape != (H, W) else f

    # baseline fields (z-space, NaN outside support)
    def base_field(b, p):
        g, o, gv, ov = p["gz"], p["oz"], p["gv"] & lake_mask, p["ov"] & lake_mask
        f = np.full((H, W), np.nan, np.float32)
        if b == "goci_only":
            f[gv] = g[gv]
        elif b == "s3_only":
            f[ov] = o[ov]
        elif b == "avg_overlap":
            bm = gv & ov
            f[bm] = 0.5 * g[bm] + 0.5 * o[bm]
        elif b == "avg_union":
            bm = gv & ov
            f[bm] = 0.5 * g[bm] + 0.5 * o[bm]
            f[gv & ~ov] = g[gv & ~ov]
            f[ov & ~gv] = o[ov & ~gv]
        return f

    # ================= A_orig: reproduce RECOMPUTE_rgrad.csv for every dumped model ===========
    ref_csv = pd.read_csv(REPO / "paper" / "RECOMPUTE_rgrad.csv")
    repro = []
    for m in MAIN_MODELS + EXT_SAME_SET + EXT_CNN:
        recs = {k: [] for k in ("g", "o", "gp", "op")}
        scene_lists = []
        for sd in SEEDS:
            scenes = [s for s in order[(m, sd)] if s < SCENE_MAX and sat(s) is not None]
            rng = np.random.default_rng(PERM_SEED)
            n = len(scenes)
            shift = rng.integers(1, n, size=n)
            perm_of = {s: scenes[(i + int(shift[i])) % n] for i, s in enumerate(scenes)}
            r = {k: [] for k in recs}
            for s in scenes:
                p, f = sat(s), fld(m, sd, s)
                ff, fm = np.isfinite(f), _sobel_mag(f)
                r["g"].append(_corr_mags(fm, p["gz_mag"], lake_mask & p["gv"] & ff & p["gz_fin"]))
                r["o"].append(_corr_mags(fm, p["oz_mag"], lake_mask & p["ov"] & ff & p["oz_fin"]))
                q = sat(perm_of[s])
                r["gp"].append(_corr_mags(fm, q["gz_mag"], lake_mask & q["gv"] & ff & q["gz_fin"]))
                r["op"].append(_corr_mags(fm, q["oz_mag"], lake_mask & q["ov"] & ff & q["oz_fin"]))
            for k in recs:
                recs[k].append(np.asarray(r[k]))
            scene_lists.append(scenes)
        union = sorted({s for sl in scene_lists for s in sl})
        pos = {s: i for i, s in enumerate(union)}
        mats = {}
        for k in recs:
            M = np.full((len(union), len(SEEDS)), np.nan)
            for j, (sl, v) in enumerate(zip(scene_lists, recs[k])):
                for s, x in zip(sl, v):
                    M[pos[s], j] = x
            mats[k] = M
        idx = np.random.default_rng(BOOT_SEED).integers(0, len(union), size=(N_BOOT, len(union)))
        row, _ = summarise(mats, idx)
        ref = ref_csv[(ref_csv.lake == lake) & (ref_csv.model == m)].iloc[0]
        repro.append(dict(lake=lake, model=m, n_scenes=row["n_scenes_goci"], ref_n_scenes=int(ref.n_scenes),
                          raw_goci=row["raw_goci"], ref_raw_goci=ref.r_grad_goci_orig,
                          raw_s3=row["raw_s3"], ref_raw_s3=ref.r_grad_olci_orig,
                          floor_goci=row["floor_goci"], ref_floor_goci=ref.r_grad_goci_perm,
                          floor_s3=row["floor_s3"], ref_floor_s3=ref.r_grad_olci_perm,
                          sboth=row["sboth"], ref_sboth=ref.dense_recovery_two,
                          sboth_lo=row["sboth_lo"], ref_both_lo=ref.both_lo,
                          sboth_hi=row["sboth_hi"], ref_both_hi=ref.both_hi,
                          same_scene_order_all_seeds=all(order[(m, sd)] == order[(m, 1)] for sd in SEEDS)))
        print(f"[{lake}] A_orig {m}: Sboth {row['sboth']:.4f} (paper {ref.dense_recovery_two:.4f})", flush=True)
    pd.DataFrame(repro).to_csv(SHARDS / f"{lake}_repro.csv", index=False)

    # ================= common-set comparisons ================================================
    groups = {
        "main": (MAIN_MODELS + EXT_SAME_SET, "ignnk_c3"),     # ggnet shares the scene set; reported apart
        "cnn": (EXT_CNN, "unet_c3_gcos0p00"),
    }
    manifest, cover, scores, paired = [], [], [], []
    for gname, (models, anchor) in groups.items():
        all_dump_scenes = sorted({s for m in models for sd in SEEDS for s in order[(m, sd)]})
        common = [s for s in order[(anchor, 1)]
                  if all(s in dumps[(m, sd)] for m in models for sd in SEEDS)]
        common_eval = [s for s in common if s < SCENE_MAX and sat(s) is not None]
        n = len(common_eval)
        rng = np.random.default_rng(PERM_SEED)
        shift = rng.integers(1, n, size=n)
        perm_of = {s: common_eval[(i + int(shift[i])) % n] for i, s in enumerate(common_eval)}
        methods = [(m, sd) for m in models for sd in SEEDS] + [(b, 0) for b in BASELINES]

        # per-scene supports
        sup = {}
        for s in all_dump_scenes:
            p = sat(s)
            row = dict(lake=lake, group=gname, scene_id=s, olci_day=s[:8],
                       in_window=s < SCENE_MAX, in_split_index=p is not None,
                       **{f"dump_{m}_s{sd}": s in dumps[(m, sd)] for m in models for sd in SEEDS},
                       in_common=s in common, in_common_eval=s in perm_of)
            if p is not None:
                gv, ov = p["gv"] & lake_mask, p["ov"] & lake_mask
                fin = np.ones((H, W), bool)
                if s in perm_of:
                    for m in models:
                        for sd in SEEDS:
                            fin &= np.isfinite(fld(m, sd, s))
                S = _erode(lake_mask & gv & ov & fin)
                sup[s] = S
                row.update(olci_found=p["olci_found"], perm_partner=perm_of.get(s, ""),
                           goci_valid_px=int(gv.sum()), s3_valid_px=int(ov.sum()))
                if s in perm_of:
                    cover.append(dict(lake=lake, group=gname, scene_id=s, lake_px=int(lake_mask.sum()),
                                      goci_px=int(gv.sum()), s3_px=int(ov.sum()),
                                      both_px=int((gv & ov).sum()), union_px=int((gv | ov).sum()),
                                      both_frac=float((gv & ov).sum() / lake_mask.sum()),
                                      both_interior3x3_px=int(_erode(lake_mask & gv & ov).sum()),
                                      support_B_px=int(S.sum()),
                                      goci_interior3x3_px=int(_erode(lake_mask & gv).sum()),
                                      s3_interior3x3_px=int(_erode(lake_mask & ov).sum())))
            manifest.append(row)

        # per-scene scores for each method, both protocols
        R = {proto: {mm: {k: np.full(n, np.nan) for k in ("g", "o", "gp", "op")} for mm in methods}
             for proto in ("A_common", "B_support")}
        for i, s in enumerate(common_eval):
            p, q = sat(s), sat(perm_of[s])
            S = sup[s]
            Sg_f = S & _erode(lake_mask & q["gv"])
            So_f = S & _erode(lake_mask & q["ov"])
            for mm in methods:
                m, sd = mm
                f = base_field(m, p) if sd == 0 else fld(m, sd, s)
                ff, fm = np.isfinite(f), _sobel_mag(f)
                a = R["A_common"][mm]
                a["g"][i] = _corr_mags(fm, p["gz_mag"], lake_mask & p["gv"] & ff & p["gz_fin"])
                a["o"][i] = _corr_mags(fm, p["oz_mag"], lake_mask & p["ov"] & ff & p["oz_fin"])
                a["gp"][i] = _corr_mags(fm, q["gz_mag"], lake_mask & q["gv"] & ff & q["gz_fin"])
                a["op"][i] = _corr_mags(fm, q["oz_mag"], lake_mask & q["ov"] & ff & q["oz_fin"])
                b = R["B_support"][mm]
                b["g"][i] = _corr_mags(fm, p["gz_mag"], S, MIN_PIX_B)
                b["o"][i] = _corr_mags(fm, p["oz_mag"], S, MIN_PIX_B)
                b["gp"][i] = _corr_mags(fm, q["gz_mag"], Sg_f, MIN_PIX_B)
                b["op"][i] = _corr_mags(fm, q["oz_mag"], So_f, MIN_PIX_B)
        # store per-scene scores for audit
        for proto, RR in R.items():
            for (m, sd), d in RR.items():
                pd.DataFrame(dict(lake=lake, group=gname, protocol=proto, method=m, seed=sd,
                                  scene_id=common_eval, **d)).to_csv(
                    SHARDS / f"{lake}_{gname}_{proto}_{m}_s{sd}_perscene.csv", index=False)

        for proto, RR in R.items():
            # paired scene set: every method finite on both sensors (A) / support >= MIN_PIX_B (B)
            ok = np.ones(n, bool)
            for d in RR.values():
                ok &= np.isfinite(d["g"]) & np.isfinite(d["o"])
            for subset, keep in (("own_valid", np.ones(n, bool)), ("paired", ok)):
                if keep.sum() < 2:
                    print(f"[{lake}] {gname} {proto} {subset}: only {keep.sum()} scenes -- skipped")
                    continue
                kk = np.where(keep)[0]
                idx = np.random.default_rng(BOOT_SEED).integers(0, len(kk), size=(N_BOOT, len(kk)))
                reps_by = {}
                for name in models + BASELINES:
                    sds = [0] if name in BASELINES else list(SEEDS)
                    mats = {k: np.stack([RR[(name, sd)][k][kk] for sd in sds], axis=1)
                            for k in ("g", "o", "gp", "op")}
                    row, reps = summarise(mats, idx)
                    sp = np.array([sup[common_eval[i]].sum() for i in kk])
                    scores.append(dict(lake=lake, group=gname, protocol=proto, subset=subset, method=name,
                                       n_common_scenes=len(kk), median_support_B_px=float(np.median(sp)),
                                       **row))
                    reps_by[name] = (row, reps)
                for name in models:
                    for ref in ("avg_overlap", "avg_union"):
                        (r1, b1), (r0, b0) = reps_by[name], reps_by[ref]
                        dB, dBr = b1["both_fixed"] - b0["both_fixed"], b1["both_rs"] - b0["both_rs"]
                        dg, do = b1["g"] - b0["g"], b1["o"] - b0["o"]
                        paired.append(dict(lake=lake, group=gname, protocol=proto, subset=subset,
                                           method=name, reference=ref, common_scenes=len(kk),
                                           d_sboth=r1["sboth"] - r0["sboth"],
                                           d_sboth_lo=_ci(dB)[0], d_sboth_hi=_ci(dB)[1],
                                           d_sboth_floorrs_lo=_ci(dBr)[0], d_sboth_floorrs_hi=_ci(dBr)[1],
                                           p_boot_le0=float(np.mean(dB[np.isfinite(dB)] <= 0)),
                                           d_raw_goci=r1["raw_goci"] - r0["raw_goci"],
                                           d_raw_goci_lo=_ci(dg)[0], d_raw_goci_hi=_ci(dg)[1],
                                           d_raw_s3=r1["raw_s3"] - r0["raw_s3"],
                                           d_raw_s3_lo=_ci(do)[0], d_raw_s3_hi=_ci(do)[1]))
        print(f"[{lake}] group {gname}: {len(common)} common dump scenes, {n} evaluable", flush=True)

    pd.DataFrame(manifest).to_csv(SHARDS / f"{lake}_manifest.csv", index=False)
    pd.DataFrame(cover).to_csv(SHARDS / f"{lake}_coverage.csv", index=False)
    pd.DataFrame(scores).to_csv(SHARDS / f"{lake}_scores.csv", index=False)
    pd.DataFrame(paired).to_csv(SHARDS / f"{lake}_paired.csv", index=False)
    print(f"[{lake}] done", flush=True)


if __name__ == "__main__":
    run_lake(sys.argv[1])
