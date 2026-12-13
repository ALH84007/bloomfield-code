"""d_diff_merge.py -- assemble d_diff_guidance queue units into results/D_diff_rows.csv.gz / D_diff_fields.csv.gz
(the format read by analyze.py phase_ddiff). Reports missing / claimed-unfinished units and the device mix."""
from __future__ import annotations

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

import pandas as pd

Q = C.RES / "diff_units"


def main():
    U = json.loads((Q / "units.json").read_text())
    done = [u for u in U if (Q / "out" / f"{u['uid']}.done").exists()]
    miss = [u["uid"] for u in U if not (Q / "out" / f"{u['uid']}.done").exists()]
    stale = [m for m in miss if (Q / "claims" / f"{m}.lock").exists()]
    print(f"units {len(done)}/{len(U)} done; missing {len(miss)} (claimed-unfinished {len(stale)})")
    dev = pd.Series([(Q / "out" / f"{u['uid']}.done").read_text().split()[0] for u in done]).value_counts()
    print("device mix:", dev.to_dict())
    rows, flds = [], []
    for u in done:
        o = Q / "out" / u["uid"]
        for lst, sfx in ((rows, "rows"), (flds, "field")):
            try:
                lst.append(pd.read_csv(f"{o}.{sfx}.csv.gz"))
            except pd.errors.EmptyDataError:
                pass
    pd.concat(rows).to_csv(C.RES / "D_diff_rows.csv.gz", index=False)
    pd.concat(flds).to_csv(C.RES / "D_diff_fields.csv.gz", index=False)
    print("merged", sum(len(r) for r in rows), "rows")


if __name__ == "__main__":
    main()
