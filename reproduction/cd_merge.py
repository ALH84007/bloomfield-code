"""cd_merge.py -- assemble cd_worker unit outputs into the C_* / D_fm_* files read by analyze.py.
Reports missing units (claimed-but-unfinished = stale lock) and the device mix. Mean-field structure
(C: mean4/mean8 over seeds 0-3/0-7; D: mean5) and the D whole-field change (|f - f_D0| over lake pixels,
same seed) are computed here from the saved one-row-per-scene dump fields."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

import numpy as np
import pandas as pd

Q = C.RES / "cd_units"


def lin(f):
    return np.expm1(np.clip(f.astype(np.float32), None, 9.0))


def main():
    U = json.loads((Q / "units.json").read_text())
    done = [u for u in U if (Q / "out" / f"{u['uid']}.done").exists()]
    miss = [u["uid"] for u in U if u not in done]
    stale = [m for m in miss if (Q / "claims" / f"{m}.lock").exists()]
    print(f"units {len(done)}/{len(U)} done; missing {len(miss)} (claimed-unfinished {len(stale)})")
    if miss:
        print("missing:", miss[:20])
    dev = pd.Series([(Q / "out" / f"{u['uid']}.done").read_text().split()[0] for u in done]).value_counts()
    print("device mix:", dev.to_dict())
    lake = np.load(C.DATA_TAI / "goci" / "full" / "lake_meta_taihu.npz")["lake_mask"].astype(bool)
    sat = C.SatRef()
    for f in Q.glob("meta_*.csv"):
        cfg, ck = f.stem.split("_")[1:3]
        shutil.copy(f, C.RES / f"C_meta_{cfg}_{ck}.csv"); shutil.copy(f, C.RES / f"D_fm_meta_{cfg}_{ck}.csv")
    meta = {tuple(f.stem.split("_")[1:3]): pd.read_csv(f) for f in Q.glob("meta_*.csv")}

    blocks = {}
    for u in done:
        blocks.setdefault(u["base"], []).append(u)
    nblk = {}
    for u in U:
        nblk[u["base"]] = nblk.get(u["base"], 0) + 1
    # a base condition is usable only when ALL its row blocks are done
    done = [bl[0] for b, bl in blocks.items() if len(bl) == nblk[b]]
    print(f"complete base conditions: {len(done)}/{len(nblk)}")

    def load(u):
        rs, ss, drs, fls = [], [], [], []
        for v in sorted(blocks[u["base"]], key=lambda v: v["blk"]):
            o = Q / "out" / v["uid"]
            rs.append(pd.read_csv(f"{o}.rows.csv.gz"))
            if (Q / "out" / f"{v['uid']}.struct.csv.gz").stat().st_size > 30:
                try:
                    ss.append(pd.read_csv(f"{o}.struct.csv.gz"))
                except pd.errors.EmptyDataError:
                    pass
            z = np.load(f"{o}.dump.npz"); drs.append(z["rows"]); fls.append(z["fields"].astype(np.float32))
        r = pd.concat(rs).drop(columns=["blk"]).sort_values("row")
        s = pd.concat(ss).drop(columns=["blk"]) if ss else pd.DataFrame()
        dr = np.concatenate(drs); fl = np.concatenate(fls); o = np.argsort(dr)
        return r, s, dr[o], fl[o]

    # ---------------- C
    cr, cs = [], []
    cu = [u for u in done if u["phase"] == "C"]
    groups = {}
    for u in cu:
        r, s, dr, fl = load(u)
        cr.append(r.rename(columns={"cond": "mode"}).drop(columns=["phase"]))
        cs.append(s.rename(columns={"cond": "mode"}).drop(columns=["phase"]).assign(agg="single"))
        if u["cond"] == "euler":
            groups.setdefault((u["config"], u["ckpt"], u["steps"]), {})[u["seed"]] = (dr, fl)
    for (cfg, ck, st), d in groups.items():
        m = meta[(cfg, ck)]
        for K in (4, 8):
            if all(k in d for k in range(K)):
                dr = d[0][0]; F = sum(d[k][1] for k in range(K)) / K
                for j, r in enumerate(dr):
                    sc = m.scene.iloc[r]
                    cs.append(pd.DataFrame([dict(config=cfg, ckpt=ck, mode="euler", steps=st, seed=-1, agg=f"mean{K}",
                                                 scene=sc, **sat.scores(sc, lin(F[j])))]))
    if cr:
        pd.concat(cr).to_csv(C.RES / "C_rows.csv.gz", index=False)
        pd.concat(cs).to_csv(C.RES / "C_struct.csv.gz", index=False)

    # ---------------- D
    du = [u for u in done if u["phase"] == "D"]
    if du:
        dump = {(u["config"], u["ckpt"], u["cond"], u["seed"]): load(u) for u in du}
        drows, dst = [], []
        for (cfg, ck, cond, sd), (r, s, dr, fl) in dump.items():
            r = r.drop(columns=["phase", "steps"]).copy()
            r["dfield_abs"] = np.nan; r["field_lake_sd"] = np.nan
            b = dump.get((cfg, ck, "D0_full", sd))
            r.loc[r.row.isin(dr), "field_lake_sd"] = fl[:, lake].std(1)
            if b is not None:
                r.loc[r.row.isin(dr), "dfield_abs"] = np.abs(fl - b[3])[:, lake].mean(1)
            drows.append(r)
            dst.append(s.drop(columns=["phase", "steps"]).assign(agg="single"))
        for (cfg, ck, cond) in {(k[0], k[1], k[2]) for k in dump}:
            ss = [dump[(cfg, ck, cond, sd)] for sd in range(5) if (cfg, ck, cond, sd) in dump]
            if len(ss) == 5:
                dr = ss[0][2]; F = sum(x[3] for x in ss) / 5; m = meta[(cfg, ck)]
                for j, r in enumerate(dr):
                    sc = m.scene.iloc[r]
                    dst.append(pd.DataFrame([dict(config=cfg, ckpt=ck, cond=cond, seed=-1, agg="mean5", scene=sc,
                                                  **sat.scores(sc, lin(F[j])))]))
        pd.concat(drows).to_csv(C.RES / "D_fm_rows.csv.gz", index=False)
        pd.concat(dst).to_csv(C.RES / "D_fm_struct.csv.gz", index=False)
    print("merged")


if __name__ == "__main__":
    main()
