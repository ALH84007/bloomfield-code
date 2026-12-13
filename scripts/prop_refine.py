"""scripts/prop_refine.py — path-2 diagnostic: does multi-hop satellite-edge propagation ADD structure?

Takes an existing dumped field (default sapmm_c3_s1) and runs K Jacobi steps of anisotropic propagation
whose edge weights follow GOCI similarity (strong within a water mass, weak across a satellite edge),
with the field's own confident station pixels pinned (Dirichlet). Scores r_grad vs GOCI/OLCI before and
after, so we learn empirically whether propagation fills between-anchor structure or merely smooths.
CPU only; reads the dump, writes sapmm_prop_c3_s1 for scoring by struct_axes.py.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1]))
from dataset.scene import _apply_goci_norm, _CACHE_NPY, _CACHE_JSON
from evaluation.structure import load_field_dumps, dump_fields, grad_corr, satellite_fields_at, scene_index_map
from dataset.scene import SceneDataset

DATA = Path(os.environ["SCENE_DATA_ROOT"]); OUT = Path(os.environ["SCENE_OUT"]); META = os.environ["SCENE_META"]
SLUG = os.environ.get("PROP_SLUG", "sapmm_c3_s1"); K = int(os.environ.get("PROP_K", "8"))
TAU = float(os.environ.get("PROP_TAU", "0.4"))
mask = np.load(META)["lake_mask"].astype(bool); H, W = mask.shape
rows, cols = np.where(mask); N = len(rows)
pix = -np.ones((H, W), int); pix[rows, cols] = np.arange(N)
g = np.load(_CACHE_NPY, mmap_mode="r"); gidx = json.load(open(_CACHE_JSON))
df = pd.read_csv(DATA / "split_index.csv"); df["y"] = np.log1p(df["chl_value"] * 1000.0)
gpos = df.drop_duplicates("station_name").set_index("station_name")[["grid_row", "grid_col"]]
# 4-neighbour edges over lake pixels
EI, EJ = [], []
for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
    r2, c2 = rows + dr, cols + dc
    ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
    ok2 = ok.copy(); ok2[ok] = mask[r2[ok], c2[ok]]
    a = np.where(ok2)[0]; EI += a.tolist(); EJ += pix[r2[a], c2[a]].tolist()
EI = np.array(EI); EJ = np.array(EJ)


def goci_sim_weights(scene):
    if scene not in gidx:
        return None
    gn = _apply_goci_norm(g[gidx[scene]].astype(np.float32))
    S = np.clip(gn[0][rows, cols], -3, 3); V = gn[1][rows, cols] > 0
    dS = np.abs(S[EI] - S[EJ]); both = V[EI] & V[EJ]
    return np.where(both, np.exp(-(dS ** 2) / (2 * TAU ** 2)), 0.3)  # weak default where GOCI missing


def refine(scene, field2d):
    w = goci_sim_weights(scene)
    if w is None:
        return field2d
    x = np.nan_to_num(np.log1p(field2d[rows, cols]))              # work in log space
    # station pixels of THIS scene = Dirichlet anchors (keep the learned anchored values fixed)
    sub = df[df.scene_time_beijing == scene]
    anc = [pix[int(gpos.loc[s, "grid_row"]), int(gpos.loc[s, "grid_col"])]
           for s in sub.station_name if s in gpos.index]
    anc = np.array([p for p in anc if p >= 0]); pinned = x[anc].copy() if len(anc) else None
    deg = np.zeros(N); np.add.at(deg, EI, w); deg[deg < 1e-6] = 1e-6
    for _ in range(K):
        acc = np.zeros(N); np.add.at(acc, EI, w * x[EJ])
        x = acc / deg
        if pinned is not None:
            x[anc] = pinned
    out = np.full((H, W), np.nan, np.float32); out[rows, cols] = np.maximum(0.0, np.expm1(x))
    return out


def main():
    dump = dict(load_field_dumps(OUT)).get(SLUG)
    if dump is None:
        print(f"[prop] dump {SLUG} not found"); return
    ds = SceneDataset(pd.read_csv(DATA / "split_index.csv").reset_index(drop=True), config="C3")
    s2i = scene_index_map(ds)
    before_g, before_o, after_g, after_o, refined = [], [], [], [], {}
    for scene, fld in dump.items():
        idx = s2i.get(str(scene))
        sat = satellite_fields_at(ds, idx) if idx is not None else None
        if sat is None:
            continue
        goci, gv, olci, ov = (a[:H, :W] for a in sat)
        rf = refine(str(scene), np.asarray(fld))
        refined[scene] = rf
        before_g.append(grad_corr(np.asarray(fld), goci, mask & gv)); before_o.append(grad_corr(np.asarray(fld), olci, mask & ov))
        after_g.append(grad_corr(rf, goci, mask & gv)); after_o.append(grad_corr(rf, olci, mask & ov))
    if refined:
        dump_fields(OUT, f"{SLUG.replace('_c3_s1','')}prop_c3_s1", list(refined.keys()), np.stack(list(refined.values())))
    nm = lambda a: float(np.nanmedian(a))
    print(f"[prop] slug={SLUG} K={K} TAU={TAU} n={len(before_g)}")
    print(f"  BEFORE  GOCI={nm(before_g):.3f}  OLCI={nm(before_o):.3f}")
    print(f"  AFTER   GOCI={nm(after_g):.3f}  OLCI={nm(after_o):.3f}")
    print(f"  delta   GOCI={nm(after_g)-nm(before_g):+.3f}  OLCI={nm(after_o)-nm(before_o):+.3f}")


if __name__ == "__main__":
    main()
