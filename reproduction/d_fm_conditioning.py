"""d_fm_conditioning.py -- Phase D: FM station/satellite conditioning sensitivity (shipped ckpts, no weight change).

Fixed scenes, shipped sampler (Euler 20 steps), identical noise seeds 0..4 in every condition.
The target station is never in any input (context = scene stations minus target); no test label enters an input.
Conditions (OOD = outside the training input distribution):
  D0 full | D1 no station tokens (OOD: never seen in training, every train sample had >=1 context station?
  -> reported) | D2 cyclic shuffle of context readings within scene | D3_j drop context station j
  | D5 +/-0.5 log offset on all context readings (mild OOD) | D4 GOCI zero (in-distribution for 50% of TEST
  rows, OOD vs the >=100px training filter) / swap (other scene's GOCI) / smooth (sigma 4 px).
Writes results/D_fm_rows.csv.gz and results/D_fm_struct.csv.gz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import fm_engine as FE  # noqa: E402

import numpy as np
import pandas as pd

SEEDS = list(range(5))
RUNS = [("C2", "s1", "full"), ("C2", "s2", "core"), ("C3", "s1", "core")]


def lin(f):
    return np.expm1(np.clip(f.astype(np.float32), None, 9.0))


def main():
    scenes = json.loads((Path(__file__).parent / "fixed_scenes.json").read_text())["scenes"]
    sat = C.SatRef()
    rows_out, st_out = [], []
    for config, ck, scope in RUNS:
        E = FE.FMEngine(config, ck); meta = E.build(scenes)
        allr = list(range(len(meta))); dump = np.flatnonzero(meta.dump_row.values)
        # donor for GOCI swap: first row of the scene 37 positions later in the fixed list
        first = meta.groupby("scene").row.first(); sl = list(first.index)
        donor = {r: int(first[sl[(sl.index(meta.scene.iloc[r]) + 37) % len(sl)]]) for r in allr}
        conds = {"D0_full": None, "D1_no_stations": FE.p_drop_all_stations, "D2_shuffle": FE.p_shuffle_stations,
                 "D5_offset+0.5": FE.p_offset_stations(0.5), "D5_offset-0.5": FE.p_offset_stations(-0.5),
                 "D4_goci_zero": FE.make_sat_perturb(E, "zero"), "D4_goci_swap": FE.make_sat_perturb(E, "swap", donor),
                 "D4_goci_smooth": FE.make_sat_perturb(E, "smooth")}
        if scope == "full":
            for j in range(5):
                conds[f"D3_drop{j}"] = FE.p_drop_one(j)
        base_f = {}
        for cname, pf in conds.items():
            fsum = None
            for sd in SEEDS:
                p, fl = E.run(allr, sd, n_steps=20, perturb=pf, return_fields=True)
                rows_out.append(pd.DataFrame(dict(config=config, ckpt=ck, cond=cname, seed=sd, row=allr, pred_log=p)))
                lake = E.lake
                # whole-field change vs D0 (log/raw model space, lake pixels, ALL rows)
                if cname == "D0_full":
                    base_f[sd] = fl
                    dfield = np.zeros(len(allr))
                else:
                    dfield = np.abs(fl.astype(np.float32) - base_f[sd].astype(np.float32))[:, lake].mean(1)
                rows_out[-1]["dfield_abs"] = dfield
                rows_out[-1]["field_lake_sd"] = fl.astype(np.float32)[:, lake].std(1)
                fd = fl[dump].astype(np.float32)
                fsum = fd if fsum is None else fsum + fd
                for j, r in enumerate(dump):
                    st_out.append(dict(config=config, ckpt=ck, cond=cname, seed=sd, agg="single", scene=meta.scene.iloc[r],
                                       **sat.scores(meta.scene.iloc[r], lin(fd[j]))))
            for j, r in enumerate(dump):
                st_out.append(dict(config=config, ckpt=ck, cond=cname, seed=-1, agg="mean5", scene=meta.scene.iloc[r],
                                   **sat.scores(meta.scene.iloc[r], lin(fsum[j] / len(SEEDS)))))
            print(config, ck, cname, "done", flush=True)
        meta.assign(config=config, ckpt=ck).to_csv(C.RES / f"D_fm_meta_{config}_{ck}.csv", index=False)
        pd.concat(rows_out).to_csv(C.RES / "D_fm_rows.csv.gz", index=False)
        pd.DataFrame(st_out).to_csv(C.RES / "D_fm_struct.csv.gz", index=False)


if __name__ == "__main__":
    main()
