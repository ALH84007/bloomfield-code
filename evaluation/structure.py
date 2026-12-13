"""evaluation/structure.py — dense two-satellite field-structure metrics (protocol Q3).

r_grad(pred, sat) = Pearson correlation of Sobel gradient magnitudes over valid lake pixels.
Scored against BOTH GOCI and OLCI so a field that merely copies one sensor fails the other.
Field-model runners dump a sample of predicted fields (dump_fields); struct_axes.py scores
them post-hoc against the satellite fields (which the C3 scene tensor already carries), so no
retraining is needed and every lake/format is handled uniformly.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np


# ---- gradient-structure math ---------------------------------------------
def sobel_mag(f: np.ndarray) -> np.ndarray:
    from scipy.ndimage import sobel
    f = np.nan_to_num(f.astype(np.float32))
    gx = sobel(f, axis=1, mode="nearest"); gy = sobel(f, axis=0, mode="nearest")
    m = np.hypot(gx, gy); m[~np.isfinite(m)] = 0.0
    return m


def grad_corr(pred: np.ndarray, sat: np.ndarray, mask: np.ndarray) -> float:
    """Pearson of Sobel gradient magnitudes of pred vs sat over the valid lake pixels."""
    m = mask & np.isfinite(pred) & np.isfinite(sat)
    if m.sum() < 10:
        return np.nan
    a, b = sobel_mag(pred)[m], sobel_mag(sat)[m]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# ---- field dump / load (runner side) -------------------------------------
def _fields_dir(out_dir) -> Path:
    d = Path(out_dir) / "fields"; d.mkdir(parents=True, exist_ok=True); return d


def dump_fields(out_dir, name: str, scene_keys, fields) -> None:
    """Save predicted fields under the runner's EXACT preds slug (e.g. 'ignnk', 'ignnk_c3',
    'unet_c3_grad0p50_s1'), so struct_axes groups them exactly like ci_axes. `fields`: (n,H,W)."""
    np.savez_compressed(_fields_dir(out_dir) / f"{name}.npz",
                        scenes=np.asarray(scene_keys, dtype=object),
                        fields=np.asarray(fields, dtype=np.float32))


def dump_cnn_fields(model, loader, ordered_scenes, out_dir, name, device, n=150):
    """Dump a sample of a DIRECT-field-output CNN's predicted fields (unet/fno) for the dense
    structure axis. `model(X)` must return (B,1,H,W) log1p-CHL fields, and `ordered_scenes[i]` is the
    scene of loader row i (the test loader iterates in df_test order). Saved in CHL (expm1) space to
    match the GNN `predict_field` dumps, so r_grad is comparable across model families. Opt-in
    (SCENE_DUMP_FIELDS=1), never fatal to the run."""
    if os.environ.get("SCENE_DUMP_FIELDS") != "1":
        return
    try:
        import torch
        model.eval()
        seen: dict = {}
        row = 0
        with torch.no_grad():
            for batch in loader:
                if len(seen) >= n:
                    break
                X = batch[0].to(device, non_blocking=True)
                Yh = model(X)                                   # (B,1,H,W) log1p-CHL
                f = np.expm1(np.clip(Yh[:, 0].float().cpu().numpy(), None, 9.0))   # -> CHL
                for b in range(f.shape[0]):
                    sc = ordered_scenes[row] if row < len(ordered_scenes) else None
                    row += 1
                    if sc is not None and sc not in seen and len(seen) < n and np.isfinite(f[b]).any():
                        seen[sc] = f[b]
        if seen:
            dump_fields(out_dir, name, list(seen.keys()), np.stack(list(seen.values())))
            print(f"[structure] dumped {len(seen)} CNN fields for {name}", flush=True)
    except Exception as e:
        print(f"[structure] CNN field dump for {name} skipped ({type(e).__name__}: {e}); run unaffected.")


def dump_from_predict_field(model, dataset, out_dir, name, n=150, rng_seed=0):
    """Save a sample of predicted fields (for the post-hoc dense-structure axis) under the
    runner's preds slug `name`.

    Decoupled + fail-safe by design, so a field runner can call it in one line without risk:
      * OPT-IN — does nothing unless SCENE_DUMP_FIELDS=1 (run_lake.sh sets it), so a normal
        training run pays no cost.
      * NEVER raises — any failure is swallowed with a note, so a structure-dump problem can
        never fail the training job (whose preds are already saved).
    """
    if os.environ.get("SCENE_DUMP_FIELDS") != "1":
        return
    try:
        dataset.load_lake_meta()                       # predict_field needs the lake grid
        scenes = list(dict.fromkeys(dataset.test["scene_time_beijing"].astype(str)))
        if len(scenes) > n:
            idx = np.random.default_rng(rng_seed).permutation(len(scenes))[:n]
            scenes = [scenes[i] for i in sorted(idx)]
        fields, keep = [], []
        for s in scenes:
            try:
                f = model.predict_field(dataset, s)
                if isinstance(f, tuple):               # some models return (field, extra)
                    f = f[0]
                f = np.asarray(f, np.float32)
            except Exception:
                continue
            if f.ndim == 2 and np.isfinite(f).any():
                fields.append(f); keep.append(s)
        if fields:
            dump_fields(out_dir, name, keep, np.stack(fields))
    except Exception as e:                             # structure-dump is never fatal to training
        print(f"[structure] field dump for {name} skipped ({type(e).__name__}); run unaffected.")


def load_field_dumps(out_dir):
    """Yield (slug, {scene: field}) for each dump; slug is the runner's exact preds slug."""
    for p in sorted(_fields_dir(out_dir).glob("*.npz")):
        d = np.load(p, allow_pickle=True)
        yield p.stem, dict(zip([str(s) for s in d["scenes"]], d["fields"]))


# ---- satellite fields from the C3 scene tensor (format-agnostic) ---------
def scene_index_map(scene_dataset):
    """{scene_time_beijing -> first row index} for a C3 SceneDataset (per-row indexing)."""
    m = {}
    for i, s in enumerate(scene_dataset._df["scene_time_beijing"].astype(str).values):
        m.setdefault(s, i)
    return m


def satellite_fields_at(scene_dataset, idx: int):
    """Return (goci, goci_valid, olci, olci_valid) 2-D arrays from the C3 tensor at row idx
    (goci_norm=ch0, goci_mask=ch1, olci_norm=ch11, olci_mask=ch12), or None."""
    X = scene_dataset[idx]
    X = X[0] if isinstance(X, (tuple, list)) else X
    X = np.asarray(X.detach().cpu().numpy() if hasattr(X, "detach") else X)
    if X.ndim != 3 or X.shape[0] < 13:
        return None
    return X[0], X[1] > 0.5, X[11], X[12] > 0.5
