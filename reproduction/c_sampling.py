"""c_sampling.py -- Phase C: sampling-mechanism controls on the SHIPPED FM checkpoints (no weight change).

Fixed scene list (results/fixed_scenes.json), fixed Euler noise per (row, seed) shared by all conditions.
Euler steps {5,10,20,40,80} (shipped = 20) x seeds 0..7, for FM C2 s1 (primary) and replications.
Also a diagnostic 'one-step from observable x1' read-out at t0 in {0,0.5,0.9,0.95}.
Writes results/C_rows.csv.gz (per-row predictions) and results/C_struct.csv.gz (per-scene structure).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
from fm_engine import FMEngine  # noqa: E402

import numpy as np
import pandas as pd

STEPS = [5, 10, 20, 40, 80]
SEEDS = list(range(8))
RUNS = [("C2", "s1", STEPS), ("C2", "s2", [10, 20, 40]), ("C2", "s3", [10, 20, 40]), ("C3", "s1", [10, 20, 40])]


def lin(f):
    return np.expm1(np.clip(f.astype(np.float32), None, 9.0))   # shipped dump transform


def main():
    fx = Path(__file__).parent / "fixed_scenes.json"
    if not fx.exists():
        sc, n_ok = C.fixed_scene_list(n=150)
        fx.write_text(json.dumps(dict(scenes=sc, n_eligible=n_ok, seed=20261028, rule=">=100 valid GOCI px, >=4 stations")))
    scenes = json.loads(fx.read_text())["scenes"]
    sat = C.SatRef()
    rows_out, struct_out = [], []
    for config, ck, steps_list in RUNS:
        E = FMEngine(config, ck); meta = E.build(scenes)
        allr = list(range(len(meta))); dump = np.flatnonzero(meta.dump_row.values)
        print(f"[{config} {ck}] rows={len(meta)} scenes={meta.scene.nunique()}", flush=True)
        for st in steps_list:
            t0 = time.time(); fsum = None
            for sd in SEEDS:
                p, flds = E.run(allr, sd, n_steps=st, return_fields=True)
                rows_out.append(pd.DataFrame(dict(config=config, ckpt=ck, mode="euler", steps=st, seed=sd,
                                                  row=allr, pred_log=p)))
                fd = flds[dump].astype(np.float32)
                fsum = fd if fsum is None else fsum + fd
                for j, r in enumerate(dump):
                    s = sat.scores(meta.scene.iloc[r], lin(fd[j]))
                    struct_out.append(dict(config=config, ckpt=ck, mode="euler", steps=st, seed=sd, agg="single",
                                           scene=meta.scene.iloc[r], **s))
                if sd in (3, 7):
                    K = sd + 1
                    for j, r in enumerate(dump):
                        s = sat.scores(meta.scene.iloc[r], lin(fsum[j] / K))
                        struct_out.append(dict(config=config, ckpt=ck, mode="euler", steps=st, seed=-1,
                                               agg=f"mean{K}", scene=meta.scene.iloc[r], **s))
            print(f"  steps={st}: {time.time()-t0:.0f}s", flush=True)
        if (config, ck) == ("C2", "s1"):
            for t0v in (0.0, 0.5, 0.9, 0.95):
                for sd in SEEDS[:4]:
                    p, flds = E.run(allr, sd, mode="onestep", t0=t0v, return_fields=True)
                    rows_out.append(pd.DataFrame(dict(config=config, ckpt=ck, mode=f"onestep{t0v}", steps=1, seed=sd,
                                                      row=allr, pred_log=p)))
                    for j, r in enumerate(dump):
                        s = sat.scores(meta.scene.iloc[r], lin(flds[r].astype(np.float32)))
                        struct_out.append(dict(config=config, ckpt=ck, mode=f"onestep{t0v}", steps=1, seed=sd,
                                               agg="single", scene=meta.scene.iloc[r], **s))
        meta.assign(config=config, ckpt=ck).to_csv(C.RES / f"C_meta_{config}_{ck}.csv", index=False)
        pd.concat(rows_out).to_csv(C.RES / "C_rows.csv.gz", index=False)
        pd.DataFrame(struct_out).to_csv(C.RES / "C_struct.csv.gz", index=False)
    print("done")


if __name__ == "__main__":
    main()
