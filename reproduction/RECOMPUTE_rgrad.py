"""RECOMPUTE_rgrad.py -- audit re-computation of the satellite-referenced r_grad metric.

Read-only w.r.t. the benchmark code: this is a NEW script; nothing under
lake_benchmark_transfer/ or paper/*.tex is modified.

It (1) reproduces benchmarks/outputs/<lake>/struct_axes.csv exactly, then adds three
fixes the original metric lacks:

  1. SPACE:  the satellite channel is per-scene z-scored LINEAR chl (goci_norm/olci_norm),
     while the field dumps are LINEAR chl (mg/m3, expm1 already applied by the runners).
     Two common-space variants are reported:
       commonlog : both fields mapped to log1p(chl) before Sobel
       commonz   : predicted field per-scene z-scored over the same valid lake pixels
                   (i.e. exactly the transform the satellite already carries)
  2. UNCERTAINTY: scene-block bootstrap 95% CI (1000 reps, seed 0) on the ORIGINAL metric.
  3. NULL FLOOR: permutation floor -- pred field of scene t scored against the satellite
     field of a random DIFFERENT scene t' (seed 0), ORIGINAL metric definition.

Usage:
    python paper/RECOMPUTE_rgrad.py              # all lakes (subprocess per lake)
    RGRAD_LAKE=tai python paper/RECOMPUTE_rgrad.py   # one lake, writes a shard
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from _paths import CODE, INPUTS, RUNS

import numpy as np
import pandas as pd

REPO = CODE
BENCH = CODE
DATA = INPUTS / "data/submitted"
PAPER = RUNS / "paper"
OUT_CSV = PAPER / "RECOMPUTE_rgrad.csv"

LAKES = ("tai", "chao", "hongze")
N_BOOT = 2000
BOOT_SEED = 0
PERM_SEED = 0
# Benchmark window ends 2024-12-31. A few Chao/Hongze field-dump scenes are 2025-02/03; drop them so
# axis 3 (r_grad) matches the stated 2021--2024 window, exactly as eval_protocol_v2.py does for axes 1/2/4.
SCENE_MAX = "20250101"


# --------------------------------------------------------------------------- math
def _sobel_mag(f: np.ndarray) -> np.ndarray:
    """Byte-identical to evaluation.structure.sobel_mag."""
    from scipy.ndimage import sobel
    f = np.nan_to_num(f.astype(np.float32))
    gx = sobel(f, axis=1, mode="nearest")
    gy = sobel(f, axis=0, mode="nearest")
    m = np.hypot(gx, gy)
    m[~np.isfinite(m)] = 0.0
    return m


def _corr_mags(a_mag: np.ndarray, b_mag: np.ndarray, m: np.ndarray) -> float:
    if m.sum() < 10:
        return np.nan
    a, b = a_mag[m], b_mag[m]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _grad_corr(pred: np.ndarray, sat: np.ndarray, mask: np.ndarray) -> float:
    """Byte-identical to evaluation.structure.grad_corr."""
    m = mask & np.isfinite(pred) & np.isfinite(sat)
    return _corr_mags(_sobel_mag(pred), _sobel_mag(sat), m)


def _zscore(f: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per-scene z-score over mask m, 0 elsewhere -- the satellite's own normalisation rule
    (dataset/scene.py::_apply_goci_norm), applied to the predicted field."""
    v = f[m]
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.zeros_like(f, dtype=np.float32)
    mu, sd = float(v.mean()), float(v.std())
    out = (np.nan_to_num(f.astype(np.float32)) - mu) / max(sd, 0.1)
    return np.where(m, out, 0.0).astype(np.float32)


def _log1p_pos(f: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(np.nan_to_num(f.astype(np.float32)), 0.0, None))


def _base(slug: str) -> str:
    return re.sub(r"_s\d+$", "", slug)


# --------------------------------------------------------------------------- per-lake
def run_lake(lake: str) -> pd.DataFrame:
    os.environ["SCENE_DATA_ROOT"] = str(DATA / lake)
    os.environ["SCENE_META"] = str(DATA / lake / "goci" / "full" / "lake_meta_taihu.npz")
    os.environ["SCENE_OUT"] = str(INPUTS / "predictions/submitted" / lake)
    sys.path.insert(0, str(BENCH))

    from evaluation.structure import (grad_corr, load_field_dumps,  # noqa: E402
                                      satellite_fields_at, scene_index_map)
    from dataset.scene import (SceneDataset, _DATA_ROOT, _apply_goci_norm,  # noqa: E402
                               _apply_olci_norm, _load_goci_channels_npz,
                               H_ORIG, W_ORIG)

    out_dir = Path(os.environ["SCENE_OUT"])
    lake_mask = np.load(os.environ["SCENE_META"])["lake_mask"].astype(bool)
    H, W = lake_mask.shape

    dumps = list(load_field_dumps(out_dir))
    print(f"[{lake}] {len(dumps)} field dumps, grid {H}x{W}", flush=True)

    split = pd.read_csv(_DATA_ROOT / "split_index.csv").reset_index(drop=True)
    ds = SceneDataset(split, config="C3")
    s2i = scene_index_map(ds)
    npz_paths = ds._npz_paths

    # ---- satellite fields straight from the caches (fast path; verified vs the tensor path)
    def raw_goci(scene: str) -> np.ndarray:
        if ds._goci_mmap is not None and scene in ds._goci_idx:
            return ds._goci_mmap[ds._goci_idx[scene]].astype(np.float32)
        if scene in npz_paths:
            return _load_goci_channels_npz(npz_paths[scene])
        return np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)

    def raw_olci(scene: str) -> np.ndarray:
        day = str(scene)[:8]
        if ds._olci_mmap is not None and day in ds._olci_idx:
            return ds._olci_mmap[ds._olci_idx[day]].astype(np.float32)
        return np.zeros((2, H_ORIG, W_ORIG), dtype=np.float32)

    sat_cache: dict[str, dict | None] = {}

    def sat_pack(scene: str):
        scene = str(scene)
        if scene in sat_cache:
            return sat_cache[scene]
        if s2i.get(scene) is None:
            sat_cache[scene] = None
            return None
        g_raw, o_raw = raw_goci(scene), raw_olci(scene)
        gz = _apply_goci_norm(g_raw)[0][:H, :W]
        gv = (g_raw[1] > 0.5)[:H, :W]
        oz = _apply_olci_norm(o_raw)[0][:H, :W]
        ov = (o_raw[1] > 0.5)[:H, :W]
        # linear chl: GOCI cache ch0 is log1p(chl); OLCI cache ch0 is raw mg/m3
        g_log = np.where(gv, g_raw[0][:H, :W], 0.0).astype(np.float32)
        o_log = np.where(ov, np.log1p(np.clip(o_raw[0][:H, :W], 0.0, None)), 0.0).astype(np.float32)
        p = dict(
            gz=gz, gv=gv, oz=oz, ov=ov, g_log=g_log, o_log=o_log,
            gz_mag=_sobel_mag(gz), oz_mag=_sobel_mag(oz),
            glog_mag=_sobel_mag(g_log), olog_mag=_sobel_mag(o_log),
            gz_fin=np.isfinite(gz), oz_fin=np.isfinite(oz),
        )
        sat_cache[scene] = p
        return p

    # ---- verify the fast path == the original satellite_fields_at tensor path
    check_scenes = [s for s, _ in [(k, v) for k, v in list(s2i.items())[:400]]][:6]
    max_dev = 0.0
    for s in check_scenes:
        ref = satellite_fields_at(ds, s2i[s])
        if ref is None:
            continue
        p = sat_pack(s)
        rg, rgv, ro, rov = (a[:H, :W] for a in ref)
        max_dev = max(max_dev,
                      float(np.abs(rg - p["gz"]).max()), float(np.abs(ro - p["oz"]).max()),
                      float(np.abs(rgv.astype(float) - p["gv"].astype(float)).max()),
                      float(np.abs(rov.astype(float) - p["ov"].astype(float)).max()))
    print(f"[{lake}] fast-path vs satellite_fields_at max |dev| over {len(check_scenes)} "
          f"scenes = {max_dev:.3e}", flush=True)
    assert max_dev < 1e-5, "fast satellite path diverges from satellite_fields_at"

    # ---- per-slug, per-scene scores
    per: dict[str, dict] = {}
    for slug, fields in dumps:
        scenes = [s for s in fields if str(s) < SCENE_MAX and sat_pack(s) is not None]
        if not scenes:
            print(f"[{lake}] {slug}: no scene matched the split index -- skipped", flush=True)
            continue
        rng = np.random.default_rng(PERM_SEED)
        n = len(scenes)
        if n > 1:
            shift = rng.integers(1, n, size=n)          # guarantees t' != t
            perm_of = {s: scenes[(i + int(shift[i])) % n] for i, s in enumerate(scenes)}
        else:
            perm_of = {}
        rec = {k: [] for k in ("g", "o", "gl", "ol", "gzz", "ozz", "gp", "op")}
        for s in scenes:
            p = sat_pack(s)
            f = np.asarray(fields[s], dtype=np.float32)
            f = f[:H, :W] if f.shape != (H, W) else f
            f_fin = np.isfinite(f)
            f_mag = _sobel_mag(f)
            mg = lake_mask & p["gv"] & f_fin & p["gz_fin"]
            mo = lake_mask & p["ov"] & f_fin & p["oz_fin"]
            # (0) original
            rec["g"].append(_corr_mags(f_mag, p["gz_mag"], mg))
            rec["o"].append(_corr_mags(f_mag, p["oz_mag"], mo))
            # (1a) common log1p space
            fl_mag = _sobel_mag(_log1p_pos(f))
            rec["gl"].append(_corr_mags(fl_mag, p["glog_mag"], mg))
            rec["ol"].append(_corr_mags(fl_mag, p["olog_mag"], mo))
            # (1b) common z space (pred z-scored over the same valid lake pixels)
            rec["gzz"].append(_corr_mags(_sobel_mag(_zscore(f, mg)), p["gz_mag"], mg))
            rec["ozz"].append(_corr_mags(_sobel_mag(_zscore(f, mo)), p["oz_mag"], mo))
            # (3) permutation floor, original metric, mismatched scene
            sp = perm_of.get(s)
            if sp is None:
                rec["gp"].append(np.nan); rec["op"].append(np.nan)
            else:
                q = sat_pack(sp)
                rec["gp"].append(_corr_mags(f_mag, q["gz_mag"],
                                            lake_mask & q["gv"] & f_fin & q["gz_fin"]))
                rec["op"].append(_corr_mags(f_mag, q["oz_mag"],
                                            lake_mask & q["ov"] & f_fin & q["oz_fin"]))
        if not np.isfinite(rec["g"]).any():
            continue
        d = per.setdefault(_base(slug), {k: [] for k in rec} | {"scenes": [], "n": 0})
        for k in rec:
            d[k].append(np.asarray(rec[k], dtype=float))
        d["scenes"].append(list(scenes))
        d["n"] = max(d["n"], int(np.isfinite(rec["g"]).sum()))
        print(f"[{lake}] {slug}: {len(scenes)} scenes  r_goci={np.nanmedian(rec['g']):.4f} "
              f"r_olci={np.nanmedian(rec['o']):.4f}", flush=True)

    # ---- aggregate: median over scenes, mean over seeds  (+ scene-block bootstrap)
    rows = []
    for model, d in per.items():
        row = dict(lake=lake, model=model, n_scenes=d["n"], n_seeds=len(d["scenes"]))
        for key, col in (("g", "r_grad_goci_orig"), ("o", "r_grad_olci_orig"),
                         ("gl", "r_grad_goci_commonlog"), ("ol", "r_grad_olci_commonlog"),
                         ("gzz", "r_grad_goci_commonz"), ("ozz", "r_grad_olci_commonz"),
                         ("gp", "r_grad_goci_perm"), ("op", "r_grad_olci_perm")):
            with np.errstate(all="ignore"):
                meds = [np.nanmedian(a) if np.isfinite(a).any() else np.nan for a in d[key]]
                row[col] = round(float(np.nanmean(meds)), 4) if np.isfinite(meds).any() else np.nan
        # scene-block bootstrap on the ORIGINAL metric: scenes x seeds matrix, resample rows
        for key, lo_c, hi_c in (("g", "r_grad_goci_lo", "r_grad_goci_hi"),
                                ("o", "r_grad_olci_lo", "r_grad_olci_hi")):
            union = sorted({s for sl in d["scenes"] for s in sl})
            pos = {s: i for i, s in enumerate(union)}
            M = np.full((len(union), len(d["scenes"])), np.nan)
            for j, (sl, vals) in enumerate(zip(d["scenes"], d[key])):
                for s, v in zip(sl, vals):
                    M[pos[s], j] = v
            if not np.isfinite(M).any():
                row[lo_c] = row[hi_c] = np.nan
                continue
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, M.shape[0], size=(N_BOOT, M.shape[0]))
            with np.errstate(all="ignore"):
                reps = np.nanmean(np.nanmedian(M[idx, :], axis=1), axis=1)
            reps = reps[np.isfinite(reps)]
            row[lo_c] = round(float(np.percentile(reps, 2.5)), 4) if reps.size else np.nan
            row[hi_c] = round(float(np.percentile(reps, 97.5)), 4) if reps.size else np.nan
        # joint scene-block bootstrap for Both = min(excess_goci, excess_olci), min taken INSIDE each
        # replicate on the SAME resampled scenes (perm floors held at their measured values).
        union = sorted({s for sl in d["scenes"] for s in sl})
        pos = {s: i for i, s in enumerate(union)}
        def _mat(key):
            M = np.full((len(union), len(d["scenes"])), np.nan)
            for j, (sl, vals) in enumerate(zip(d["scenes"], d[key])):
                for s, v in zip(sl, vals):
                    M[pos[s], j] = v
            return M
        Mg, Mo = _mat("g"), _mat("o")
        pg, po = row.get("r_grad_goci_perm"), row.get("r_grad_olci_perm")
        row["dense_recovery_two"] = (
            round(float(min(row["r_grad_goci_orig"] - pg, row["r_grad_olci_orig"] - po)), 4)
            if np.isfinite([row["r_grad_goci_orig"], row["r_grad_olci_orig"], pg, po]).all() else np.nan)
        if np.isfinite(Mg).any() and np.isfinite(Mo).any() and np.isfinite(pg) and np.isfinite(po):
            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, Mg.shape[0], size=(N_BOOT, Mg.shape[0]))
            with np.errstate(all="ignore"):
                eg = np.nanmean(np.nanmedian(Mg[idx, :], axis=1), axis=1) - pg
                eo = np.nanmean(np.nanmedian(Mo[idx, :], axis=1), axis=1) - po
                both = np.minimum(eg, eo)
            both = both[np.isfinite(both)]
            row["both_lo"] = round(float(np.percentile(both, 2.5)), 4) if both.size else np.nan
            row["both_hi"] = round(float(np.percentile(both, 97.5)), 4) if both.size else np.nan
        else:
            row["both_lo"] = row["both_hi"] = np.nan
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("r_grad_goci_orig", ascending=False)

    # ---- reproduction check vs the shipped struct_axes.csv
    ref_p = out_dir / "struct_axes.csv"
    if ref_p.exists():
        ref = pd.read_csv(ref_p)
        mrg = ref.merge(df, on="model", how="outer", indicator=True)
        both = mrg[mrg["_merge"] == "both"]
        dg = (both["r_grad_goci"] - both["r_grad_goci_orig"]).abs()
        do = (both["r_grad_olci"] - both["r_grad_olci_orig"]).abs()
        print(f"\n[{lake}] REPRO vs struct_axes.csv: matched {len(both)}/{len(ref)} models; "
              f"max|dgoci|={dg.max():.5f} max|dolci|={do.max():.5f}", flush=True)
        bad = both[(dg > 5e-4) | (do > 5e-4)]
        if len(bad):
            print(bad[["model", "r_grad_goci", "r_grad_goci_orig",
                       "r_grad_olci", "r_grad_olci_orig"]].to_string(index=False))
        only_ref = mrg[mrg["_merge"] == "left_only"]["model"].tolist()
        only_new = mrg[mrg["_merge"] == "right_only"]["model"].tolist()
        if only_ref:
            print(f"[{lake}] in struct_axes.csv only: {only_ref}")
        if only_new:
            print(f"[{lake}] new only: {only_new}")
    else:
        print(f"[{lake}] no struct_axes.csv to compare against")
    return df


def main():
    PAPER.mkdir(parents=True, exist_ok=True)
    lake = os.environ.get("RGRAD_LAKE")
    if lake:
        df = run_lake(lake)
        df.to_csv(PAPER / f".rgrad_shard_{lake}.csv", index=False)
        return
    shards = []
    for lk in LAKES:
        env = dict(os.environ, RGRAD_LAKE=lk)
        r = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env)
        p = PAPER / f".rgrad_shard_{lk}.csv"
        if r.returncode == 0 and p.exists():
            shards.append(pd.read_csv(p))
        else:
            print(f"!! lake {lk} FAILED (rc={r.returncode}) -- not included")
    if shards:
        out = pd.concat(shards, ignore_index=True)
        cols = ["lake", "model", "n_scenes", "n_seeds",
                "r_grad_goci_orig", "r_grad_goci_commonlog", "r_grad_goci_commonz",
                "r_grad_goci_lo", "r_grad_goci_hi", "r_grad_goci_perm",
                "r_grad_olci_orig", "r_grad_olci_commonlog", "r_grad_olci_commonz",
                "r_grad_olci_lo", "r_grad_olci_hi", "r_grad_olci_perm",
                "dense_recovery_two", "both_lo", "both_hi"]
        out = out[cols].sort_values(["lake", "r_grad_goci_orig"], ascending=[True, False])
        out.to_csv(OUT_CSV, index=False)
        print(f"\nwrote {OUT_CSV}  ({len(out)} lake x model rows)")


if __name__ == "__main__":
    main()
