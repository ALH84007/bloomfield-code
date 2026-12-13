"""scripts/struct_axes.py — dense two-satellite field-structure axis (protocol Q3).

Scores each field model's reconstructed field against BOTH satellites over the lake pixels:
  r_grad_GOCI, r_grad_OLCI = median-over-scenes Sobel-gradient correlation vs each sensor,
  and the change vs the model's own C1 (station-only) field, dr_grad_* (credits ADDED
structure, not input copying). Read WITH r_struct from ci_axes.csv: real structure agrees with
truth AND both sensors; copying one sensor fails the other. Post-hoc on the field dumps that
runners write (evaluation.structure.dump_*), so no retraining. Comparable across lakes.

  python scripts/struct_axes.py
"""
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1]))
from evaluation.structure import grad_corr, load_field_dumps, satellite_fields_at, scene_index_map
from dataset.scene import SceneDataset, _DATA_ROOT

OUT = Path(os.environ.get("SCENE_OUT", str(Path(__file__).parents[1] / "outputs")))


def _lake_mask():
    return np.load(os.environ["SCENE_META"])["lake_mask"].astype(bool)


def _base(slug):        # strip seed suffix -> group multi-seed together (like ci_axes)
    return re.sub(r"_s\d+$", "", slug)


def _to_c1(base):       # the model's own station-only sibling, for dr_grad
    return re.sub(r"([_/])c[2-4]", r"\1c1", re.sub(r"([_/])C[2-4]", r"\1C1", base))


def main():
    dumps = list(load_field_dumps(OUT))
    if not dumps:
        print(f"[struct_axes] no field dumps under {OUT}/fields — run models first "
              f"(field runners write them at predict time). Skipping.")
        return
    lake = _lake_mask()
    df = pd.read_csv(_DATA_ROOT / "split_index.csv").reset_index(drop=True)
    ds = SceneDataset(df, config="C3")         # carries goci_norm + olci_norm per scene
    s2i = scene_index_map(ds)
    sat_cache = {}
    per = {}                                   # base slug -> {g:[per-seed medians], o:[], n}
    for slug, fields in dumps:
        rg, ro = [], []
        for scene, fld in fields.items():
            if scene not in sat_cache:
                idx = s2i.get(str(scene))
                sat_cache[scene] = satellite_fields_at(ds, idx) if idx is not None else None
            sat = sat_cache[scene]
            if sat is None:
                continue
            H, W = lake.shape                       # crop CNN/satellite pad (224x288) -> lake grid
            goci, gv, olci, ov = (a[:H, :W] for a in sat)
            f = np.asarray(fld); f = f[:H, :W] if f.shape != (H, W) else f
            rg.append(grad_corr(f, goci, lake & gv))
            ro.append(grad_corr(f, olci, lake & ov))
        if not rg or not np.isfinite(rg).any():
            continue
        d = per.setdefault(_base(slug), {"g": [], "o": [], "n": 0})
        d["g"].append(np.nanmedian(rg)); d["o"].append(np.nanmedian(ro))
        d["n"] = max(d["n"], int(np.isfinite(rg).sum()))
    rows = {b: dict(model=b,
                    r_grad_goci=round(float(np.nanmean(v["g"])), 4),
                    r_grad_olci=round(float(np.nanmean(v["o"])), 4),
                    n_scenes=v["n"]) for b, v in per.items()}
    df = pd.DataFrame(rows.values())
    # dr_grad = change vs the model's own C1 field (credit ADDED structure, not input copying)
    for s in ("goci", "olci"):
        df[f"dr_grad_{s}"] = df["model"].map(
            lambda b: round(rows[b][f"r_grad_{s}"] - rows[_to_c1(b)][f"r_grad_{s}"], 4)
            if _to_c1(b) in rows and _to_c1(b) != b else np.nan)
    df = df.sort_values("r_grad_goci", ascending=False)
    df.to_csv(OUT / "struct_axes.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nsaved {OUT/'struct_axes.csv'} ({len(df)} model-configs). Read WITH ci_axes.csv "
          f"r_struct: real structure = truth-anchored r_struct up AND dr_grad up on BOTH sensors.")


if __name__ == "__main__":
    main()
