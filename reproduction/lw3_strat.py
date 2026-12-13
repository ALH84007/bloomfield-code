"""lw3_strat.py -- Uxs3-LW3: satellite-availability stratification of IGNNK / MMGN (C1/C2/C3).

CPU only, read-only on every input. No retraining, no threshold/model re-selection.

Two data versions are processed SEPARATELY and written to separate folders (never mixed):
  submitted : lake_benchmark_transfer/data/<lake>/split_index.csv + benchmarks/outputs/<lake>/preds_*
              (= the predictions behind submitted Tables 9-11; Chao/Hongze carry the known >2 h alignment defect)
  review    : rebuttal_audit/experiments_v2 alignment_fixed split + retrained_models/<lake>/preds_*
              (Tai = same original data, rerun)

Availability is defined ONLY from satellite inputs (cache validity masks), never from test labels:
  scene-level   GOCI : # valid GOCI pixels inside the lake mask for the record's scene_time_beijing
                       (scene absent from goci_cache => 0)
                S3   : # valid Sentinel-3 pixels inside the lake mask on the record's Beijing date
                       (= the C3 input rule, dataset/scene.py::_load_olci_norm, day = scene[:8])
  station-pixel      : validity mask at (grid_row, grid_col) of the target station
  common support     : both sensors valid at the target station pixel
Strata thresholds G0 (=0) / G1 (1-99) / G2 (>=100) are the ones already used in
generative_failure_analysis/scripts/b_failure.py.

Value = 1 - RMSE_model / RMSE_clim, both recomputed on the SAME rows of each stratum (log1p space);
RMSE_clim from the climate_mean predictions (per-station training climatology), as in
paper/eval_protocol_v2.py. Seed-mean of y_pred over s1..s3 then clip [0, 229] (paper rule).
All six model groups + climatology are inner-joined on (scene, station) first, so every model is scored
on one identical row set. CIs: scene-block bootstrap (B=2000), paired (same scene draws for all models).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from _paths import INPUTS, RUNS

import numpy as np
import pandas as pd

ROOT = INPUTS
OUTD = RUNS / "lw3"
VERS = {
    "submitted": dict(data=INPUTS / "data/submitted",
                      preds=INPUTS / "predictions/submitted"),
    "review": dict(data=INPUTS / "data/p0",
                   preds=INPUTS / "predictions/p0_retrained"),
}
LAKES = ["tai", "chao", "hongze"]
MODELS = [f"{m}_c{c}" for m in ("ignnk", "mmgn") for c in (1, 2, 3)]
KEY = ["scene_time_beijing", "station_name"]
SCENE_MAX = "20250101"
PHYS_MAX = 229.0
NBOOT = 2000


# ------------------------------------------------------------------ satellite availability
def sat_tables(data_dir, lake):
    d = data_dir / lake
    lake_m = np.load(d / "goci/full/lake_meta_taihu.npz")["lake_mask"].astype(bool)
    g = np.load(d / "goci_cache.npy", mmap_mode="r"); gi = json.load(open(d / "goci_scenes.json"))
    o = np.load(d / "olci_cache.npy", mmap_mode="r"); oi = json.load(open(d / "olci_dates.json"))
    return lake_m, g, gi, o, oi


def scene_counts(cache, idx, lake_m, keys):
    """valid-in-lake pixel count and valid-outside-lake count per key (0 if key absent)."""
    nin, nout = {}, {}
    for k in keys:
        j = idx.get(k)
        if j is None:
            nin[k] = 0; nout[k] = 0; continue
        v = np.asarray(cache[j, 1]) > 0.5
        nin[k] = int((v & lake_m).sum()); nout[k] = int((v & ~lake_m).sum())
    return nin, nout


def annotate(df, lake_m, g, gi, o, oi):
    """Per-record availability columns (inputs only)."""
    df = df.copy()
    df["scene_time_beijing"] = df.scene_time_beijing.astype(str)
    df["day"] = df.scene_time_beijing.str.slice(0, 8)
    sc = df.scene_time_beijing.unique(); dy = df.day.unique()
    gn, _ = scene_counts(g, gi, lake_m, sc)
    on, _ = scene_counts(o, oi, lake_m, dy)
    df["goci_scene_px"] = df.scene_time_beijing.map(gn).astype(int)
    df["s3_scene_px"] = df.day.map(on).astype(int)
    r, c = df.grid_row.astype(int).values, df.grid_col.astype(int).values
    gt = np.zeros(len(df), bool); ot = np.zeros(len(df), bool)
    for key, cache, idx, out in ((df.scene_time_beijing.values, g, gi, gt), (df.day.values, o, oi, ot)):
        for k, sel in pd.Series(np.arange(len(df))).groupby(key).groups.items():
            j = idx.get(k)
            if j is None:
                continue
            sel = np.asarray(sel)
            out[sel] = np.asarray(cache[j, 1])[r[sel], c[sel]] > 0.5
    df["goci_tgt"] = gt; df["s3_tgt"] = ot
    return df


def station_pixel_any(df, data_dir, lake, g, gi, o, oi):
    """Per record: # station pixels (all stations of the lake, from that version's split_index) with a valid
    GOCI/S3 retrieval, and whether any station pixel OTHER than the target is valid. Uses inputs only."""
    sm = pd.read_csv(data_dir / lake / "split_index.csv", usecols=["station_name", "grid_row", "grid_col"])
    sm = sm.drop_duplicates("station_name")
    names = sm.station_name.tolist(); R = sm.grid_row.astype(int).values; Cc = sm.grid_col.astype(int).values
    pos = {n: i for i, n in enumerate(names)}
    out = {}
    for tag, key, cache, idx in (("goci", df.scene_time_beijing, g, gi), ("s3", df.day, o, oi)):
        V = {}
        for k in key.unique():
            j = idx.get(k)
            V[k] = (np.asarray(cache[j, 1])[R, Cc] > 0.5) if j is not None else np.zeros(len(names), bool)
        tot = np.array([V[k].sum() for k in key])
        own = np.array([V[k][pos[s]] if s in pos else False for k, s in zip(key, df.station_name)])
        out[f"{tag}_nstn_valid"] = tot
        out[f"{tag}_other_stn"] = (tot - own.astype(int)) > 0
    return pd.DataFrame(out, index=df.index)


# ------------------------------------------------------------------ predictions
def load_group(pred_dir, lake, slug):
    files = sorted((pred_dir / lake).glob(f"preds_{slug}_s[0-9].csv"))
    if not files and (pred_dir / lake / f"preds_{slug}.csv").exists():
        files = [pred_dir / lake / f"preds_{slug}.csv"]
    if not files:
        return None, []
    wide, seeds = None, []
    for f in files:
        d = pd.read_csv(f)
        d["scene_time_beijing"] = d.scene_time_beijing.astype(str)
        d = d[d.scene_time_beijing < SCENE_MAX]
        tcol = "chl_mg_m3" if "chl_mg_m3" in d.columns else "y_true"
        sd = re.search(r"_s(\d)$", f.stem); sd = f"s{sd.group(1)}" if sd else "s1"
        seeds.append(sd)
        d = d.dropna(subset=[tcol, "y_pred"]).rename(columns={tcol: "_t", "y_pred": sd})
        cols = KEY + ([sd] if wide is not None else ["_t", sd])
        d = d[cols].drop_duplicates(KEY)
        wide = d if wide is None else wide.merge(d, on=KEY, how="inner")
    return wide, seeds


def build_eval_table(ver, lake):
    vd = VERS[ver]
    clim, _ = load_group(vd["preds"], lake, "climate_mean")
    base = clim.rename(columns={"s1": "clim"})
    base["clim"] = np.clip(base.clim, 0, PHYS_MAX)
    seeds_by, missing = {}, []
    for m in MODELS:
        w, sds = load_group(vd["preds"], lake, m)
        if w is None:
            missing.append(m); continue
        w = w.drop(columns=["_t"])
        w[m] = np.clip(w[sds].mean(1), 0, PHYS_MAX)
        w = w.rename(columns={s: f"{m}|{s}" for s in sds})
        for s in sds:
            w[f"{m}|{s}"] = np.clip(w[f"{m}|{s}"], 0, PHYS_MAX)
        seeds_by[m] = sds
        n0 = len(base)
        base = base.merge(w, on=KEY, how="inner")
        if len(base) != n0:
            print(f"  [{ver}/{lake}] {m}: common rows {n0} -> {len(base)}")
    si = pd.read_csv(vd["data"] / lake / "split_index.csv")
    si["scene_time_beijing"] = si.scene_time_beijing.astype(str)
    te = si[(si.split == "test") & (si.scene_time_beijing < SCENE_MAX)].drop_duplicates(KEY)
    base = base.merge(te[KEY + ["grid_row", "grid_col"]], on=KEY, how="left")
    assert base.grid_row.notna().all(), "prediction rows not found in split_index test"
    return base, seeds_by, missing, len(te)


# ------------------------------------------------------------------ metrics
def stratum_block(T, mask, label, family, seeds_by, rng_seed=0):
    """Absolute metrics + paired deltas on the rows `mask` of table T."""
    sub = T[mask]
    if len(sub) == 0:
        return []
    yl = np.log1p(sub._t.values)
    sc_codes, sc_uni = pd.factorize(sub.scene_time_beijing)
    nsc = len(sc_uni); nrow_sc = np.bincount(sc_codes, minlength=nsc).astype(float)
    rng = np.random.default_rng(rng_seed)
    W = rng.multinomial(nsc, np.full(nsc, 1.0 / nsc), size=NBOOT).astype(float)  # (B, nsc) scene counts
    n_b = W @ nrow_sc

    def sse_sc(pred_mg):
        e = yl - np.log1p(pred_mg)
        return np.bincount(sc_codes, e ** 2, nsc), np.bincount(sc_codes, np.abs(e), nsc), e

    c_sse, _, _ = sse_sc(sub.clim.values)
    rmse_c = np.sqrt(c_sse.sum() / len(sub)); rmse_c_b = np.sqrt(W @ c_sse / n_b)
    rows, val_b, val = [], {}, {}
    for m in seeds_by:
        sse, sae, e = sse_sc(sub[m].values)
        rmse = np.sqrt(sse.sum() / len(sub))
        v = 1 - rmse / rmse_c
        vb = 1 - np.sqrt(W @ sse / n_b) / rmse_c_b
        val[m], val_b[m] = v, vb
        seed_v = {}
        for s in seeds_by[m]:
            es = yl - np.log1p(sub[f"{m}|{s}"].values)
            seed_v[s] = 1 - np.sqrt(np.mean(es ** 2)) / rmse_c
        rows.append(dict(stratum_family=family, stratum=label, model=m.split("_")[0], config=m.split("_")[1].upper(),
                         n_rows=len(sub), n_scenes=nsc, RMSE_log_clim=rmse_c,
                         Value=v, Value_lo=np.percentile(vb, 2.5), Value_hi=np.percentile(vb, 97.5),
                         RMSE_log=rmse, MAE_log=np.abs(e).mean(), bias_log=float(-e.mean()),
                         **{f"Value_{s}": seed_v[s] for s in sorted(seed_v)},
                         Value_seed_sd=float(np.std(list(seed_v.values()), ddof=1)) if len(seed_v) > 1 else np.nan))
    # paired deltas within model
    for r in rows:
        m = f"{r['model']}_{r['config'].lower()}"
        for a, b, tag in (("c1", "c2", "dC2_C1"), ("c1", "c3", "dC3_C1"), ("c2", "c3", "dC3_C2")):
            if m.endswith(b):
                ma = m[:-2] + a
                if ma in val:
                    d = val[m] - val[ma]; db = val_b[m] - val_b[ma]
                    r[tag] = d; r[tag + "_lo"] = np.percentile(db, 2.5); r[tag + "_hi"] = np.percentile(db, 97.5)
                    r[tag + "_P_le0"] = float((db <= 0).mean())
                    # seed-matched per-seed deltas (seed k vs seed k; configs trained independently)
                    sds = [s for s in seeds_by[m] if s in seeds_by[ma]]
                    r[tag + "_per_seed"] = ";".join(f"{s}:{r[f'Value_{s}'] - val_seed(T, mask, ma, s, rmse_c):+.3f}" for s in sds)
    return rows


def val_seed(T, mask, m, s, rmse_c):
    sub = T[mask]
    e = np.log1p(sub._t.values) - np.log1p(sub[f"{m}|{s}"].values)
    return 1 - np.sqrt(np.mean(e ** 2)) / rmse_c


def add_strata(T):
    gpx, spx = T.goci_scene_px.values, T.s3_scene_px.values
    S = {}
    S["GOCI_scene"] = [("ALL", np.ones(len(T), bool)), ("G0 (0 px)", gpx == 0), ("G1 (1-99 px)", (gpx > 0) & (gpx < 100)),
                       ("G2 (>=100 px)", gpx >= 100), ("GOCI present (G1+G2)", gpx > 0)]
    S["S3_scene"] = [("ALL", np.ones(len(T), bool)), ("S0 (no S3 px)", spx == 0), ("S1 (S3 present)", spx > 0)]
    S["joint_scene"] = [("Neither", (gpx == 0) & (spx == 0)), ("GOCI only", (gpx > 0) & (spx == 0)),
                        ("S3 only", (gpx == 0) & (spx > 0)), ("Both", (gpx > 0) & (spx > 0))]
    gt, st = T.goci_tgt.values, T.s3_tgt.values
    S["target_pixel"] = [
        ("GOCI tgt valid", gt), ("GOCI tgt invalid", ~gt),
        ("GOCI scene present & tgt invalid", (gpx > 0) & ~gt),
        ("GOCI scene present & tgt invalid & other stn px valid", (gpx > 0) & ~gt & T.goci_other_stn.values),
        ("GOCI scene present & tgt invalid & no stn px valid", (gpx > 0) & ~gt & ~T.goci_other_stn.values),
        ("S3 tgt valid", st), ("S3 tgt invalid", ~st),
        ("S3 scene present & tgt invalid", (spx > 0) & ~st),
        ("S3 scene present & tgt invalid & other stn px valid", (spx > 0) & ~st & T.s3_other_stn.values),
        ("S3 scene present & tgt invalid & no stn px valid", (spx > 0) & ~st & ~T.s3_other_stn.values),
        ("Common support (both tgt valid)", gt & st)]
    return S


# ------------------------------------------------------------------ Task A
def coverage_counts(ver, lake, T_test):
    vd = VERS[ver]
    lake_m, g, gi, o, oi = sat_tables(vd["data"], lake)
    si = pd.read_csv(vd["data"] / lake / "split_index.csv")
    si["scene_time_beijing"] = si.scene_time_beijing.astype(str)
    si = si[si.scene_time_beijing < SCENE_MAX]
    out = []
    A = annotate(si, lake_m, g, gi, o, oi)
    A = pd.concat([A, station_pixel_any(A, vd["data"], lake, g, gi, o, oi)], axis=1)
    for scope, D in (("all splits 2021-2024", A), ("test (2024 H2), raw split rows", A[A.split == "test"]),
                     ("test, evaluated rows (all 6 models + clim)", T_test)):
        n = len(D); nsc = D.scene_time_beijing.nunique()
        sc = D.drop_duplicates("scene_time_beijing")
        dy = D.drop_duplicates("day")
        gp, sp = D.goci_scene_px.values > 0, D.s3_scene_px.values > 0
        gt, st = D.goci_tgt.values, D.s3_tgt.values
        r = dict(version=ver, lake=lake, scope=scope, n_records=n, n_goci_scenes=nsc,
                 n_goci_scenes_in_cache=int(sc.scene_time_beijing.isin(gi).sum()),
                 scenes_goci_empty=int((sc.goci_scene_px == 0).sum()), scenes_goci_empty_frac=float((sc.goci_scene_px == 0).mean()),
                 scenes_goci_present=int((sc.goci_scene_px > 0).sum()), scenes_goci_ge100=int((sc.goci_scene_px >= 100).sum()),
                 n_days=len(dy), days_s3_present=int((dy.s3_scene_px > 0).sum()), days_s3_present_frac=float((dy.s3_scene_px > 0).mean()),
                 scenes_s3_present=int((sc.s3_scene_px > 0).sum()), scenes_s3_present_frac=float((sc.s3_scene_px > 0).mean()),
                 rec_goci_scene_present=int(gp.sum()), rec_goci_scene_present_frac=float(gp.mean()),
                 rec_goci_G0=int((D.goci_scene_px == 0).sum()), rec_goci_G1=int(((D.goci_scene_px > 0) & (D.goci_scene_px < 100)).sum()),
                 rec_goci_G2=int((D.goci_scene_px >= 100).sum()),
                 rec_goci_tgt_valid=int(gt.sum()), rec_goci_tgt_valid_frac=float(gt.mean()),
                 rec_s3_scene_present=int(sp.sum()), rec_s3_scene_present_frac=float(sp.mean()),
                 rec_s3_tgt_valid=int(st.sum()), rec_s3_tgt_valid_frac=float(st.mean()),
                 rec_scene_both=int((gp & sp).sum()), rec_scene_goci_only=int((gp & ~sp).sum()),
                 rec_scene_s3_only=int((~gp & sp).sum()), rec_scene_neither=int((~gp & ~sp).sum()),
                 rec_tgt_both_common_support=int((gt & st).sum()), rec_tgt_goci_only=int((gt & ~st).sum()),
                 rec_tgt_s3_only=int((~gt & st).sum()), rec_tgt_neither=int((~gt & ~st).sum()),
                 rec_goci_scene_present_tgt_invalid=int((gp & ~gt).sum()),
                 rec_s3_scene_present_tgt_invalid=int((sp & ~st).sum()))
        out.append(r)
    # whole-archive scene statistics (Table 1 / Table 4 definitions)
    gn, gout = scene_counts(g, gi, lake_m, list(gi))
    on, oout = scene_counts(o, oi, lake_m, list(oi))
    gv = np.array(list(gn.values())); ov = np.array(list(on.values()))
    arch = dict(version=ver, lake=lake, scope="satellite archive (all cached scenes/days)",
                n_goci_scenes_in_cache=len(gi), scenes_goci_empty=int((gv == 0).sum()), scenes_goci_empty_frac=float((gv == 0).mean()),
                scenes_goci_present=int((gv > 0).sum()), scenes_goci_ge100=int((gv >= 100).sum()),
                goci_mean_valid_lake_frac=float(gv.mean() / lake_m.sum()),
                goci_valid_px_outside_lake=int(sum(gout.values())),
                n_days=len(oi), days_s3_present=int((ov > 0).sum()), days_s3_present_frac=float((ov > 0).mean()),
                s3_mean_valid_lake_frac=float(ov.mean() / lake_m.sum()), s3_valid_px_outside_lake=int(sum(oout.values())),
                lake_px=int(lake_m.sum()))
    out.append(arch)
    return out


# ------------------------------------------------------------------ main
def run_version(ver, nboot):
    global NBOOT
    NBOOT = nboot
    od = OUTD if ver == "submitted" else OUTD / "review_version"
    od.mkdir(parents=True, exist_ok=True)
    cov, fam_rows, manifest = [], [], {}
    for lake in LAKES:
        T, seeds_by, missing, n_te = build_eval_table(ver, lake)
        vd = VERS[ver]
        lake_m, g, gi, o, oi = sat_tables(vd["data"], lake)
        T = annotate(T, lake_m, g, gi, o, oi)
        T = pd.concat([T, station_pixel_any(T, vd["data"], lake, g, gi, o, oi)], axis=1)
        T.drop(columns=[c for c in T.columns if "|" in c]).to_csv(od / f"_rows_{lake}.csv.gz", index=False)
        manifest[lake] = dict(n_test_rows_split=n_te, n_eval_rows=len(T), n_eval_scenes=int(T.scene_time_beijing.nunique()),
                              seeds=seeds_by, missing_models=missing)
        print(f"[{ver}/{lake}] eval rows {len(T)} / split test rows {n_te}; missing={missing}", flush=True)
        cov += coverage_counts(ver, lake, T)
        for fam, strata in add_strata(T).items():
            for i, (lab, mk) in enumerate(strata):
                for r in stratum_block(T, mk, lab, fam, seeds_by, rng_seed=i):
                    r.update(version=ver, lake=lake); fam_rows.append(r)
    C = pd.DataFrame(cov); C.to_csv(od / "01_SATELLITE_COVERAGE_COUNTS.csv", index=False)
    R = pd.DataFrame(fam_rows)
    lead = ["version", "lake", "stratum_family", "stratum", "model", "config", "n_rows", "n_scenes"]
    R = R[lead + [c for c in R.columns if c not in lead]]
    for fam, fn in (("GOCI_scene", "02_GOCI_STRATIFIED_RESULTS.csv"), ("S3_scene", "03_SENTINEL3_STRATIFIED_RESULTS.csv"),
                    ("joint_scene", "04_JOINT_COVERAGE_RESULTS.csv"), ("target_pixel", "05_TARGET_PIXEL_AVAILABILITY.csv")):
        R[R.stratum_family == fam].dropna(axis=1, how="all").to_csv(od / fn, index=False)
    json.dump(dict(version=ver, nboot=NBOOT, data=str(VERS[ver]["data"]), preds=str(VERS[ver]["preds"]), lakes=manifest),
              open(od / "_manifest.json", "w"), indent=1, default=str)
    return C, R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="*", default=["submitted", "review"])
    ap.add_argument("--nboot", type=int, default=2000)
    a = ap.parse_args()
    for v in a.versions:
        run_version(v, a.nboot)
