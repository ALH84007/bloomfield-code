"""table13_check.py -- reproduce the submitted Table 13 match-up n (1x1) with the shipped matchup_bw.py functions,
and contrast its unit (unique in-situ observation, |dt|<=180 min, S3 by pass time) with the benchmark unit
(scene-station record, S3 by Beijing date = C3 input rule). Read-only; imports matchup_bw without running main().
Submitted data only (Table 13 is a submitted-version table)."""
import sys
from pathlib import Path
from _paths import CODE, INPUTS, RUNS

import numpy as np
import pandas as pd

sys.path.insert(0, str(CODE / "scripts"))
import os
os.environ.setdefault("BLOOMFIELD_DATA", str(INPUTS / "data/submitted"))
import matchup_bw as M  # noqa: E402

OUT = RUNS / "lw3"
OUT.mkdir(parents=True, exist_ok=True)
ref = pd.read_csv(INPUTS / "predictions/submitted/matchup_bw.csv")
rows = []
for lake in M.LAKES:
    obs = M.build_insitu(lake)
    truth = obs.truth_mgm3.values
    g = M.extract_goci(lake, obs)
    o = M.extract_olci(lake, obs)
    n_g = M.corrs(g["1x1"], truth)[0]
    n_o = M.corrs(o[("1x1", "noqc")], truth)[0]
    n_oq = M.corrs(o[("1x1", "qc")], truth)[0]
    r = ref[(ref.lake == lake) & (ref.protocol == "1x1")]
    rows.append(dict(lake=lake, unique_insitu_obs=len(obs),
                     obs_with_goci_scene_within_180min=int((obs.goci_dt_min <= M.TIME_TOL_MIN).sum()),
                     goci_1x1_n_reproduced=n_g, goci_1x1_n_table13=int(r[r.sensor == "GOCI"].n.iloc[0]),
                     s3_1x1_noqc_n_reproduced=n_o, s3_1x1_noqc_n_table13=int(r[(r.sensor == "OLCI") & (r.qc == "noqc")].n.iloc[0]),
                     s3_1x1_qc_n_reproduced=n_oq, s3_1x1_qc_n_table13=int(r[(r.sensor == "OLCI") & (r.qc == "qc")].n.iloc[0])))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "01b_TABLE13_REPRODUCTION.csv", index=False)
