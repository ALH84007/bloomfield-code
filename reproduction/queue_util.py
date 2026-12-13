"""queue_util.py -- atomic work-queue primitives shared by cd_worker.py and d_diff_guidance.py.

Claim protocol (per unit uid, directory Q):
  * done      : Q/out/<uid>.done exists (written LAST, after every output file was atomically renamed in place).
  * claimed   : Q/claims/<uid>.lock created with O_CREAT|O_EXCL (exactly one creator wins).
  * stale     : lock exists, no .done, and its owner is gone -- Slurm job/array-task no longer RUNNING (checked with
                one squeue call per sweep), or, for non-Slurm owners on this host, the pid is dead.
  * reclaim   : os.rename(lock -> lock.stale.<ts>.<pid>) -- only one racer's rename succeeds -- then a fresh O_EXCL
                claim. Partial outputs of the dead owner are simply overwritten (they were never marked done).
Outputs are written to '<name>.tmp.<pid>' and os.replace()d, so a reader never sees a half-written file.
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path


def owner_tag():
    j, t = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    job = f"{j}_{t}" if (j and t) else (j or "none")
    return f"host={socket.gethostname()} pid={os.getpid()} job={job} t={time.time():.0f}"


def is_done(Q: Path, uid: str) -> bool:
    return (Q / "out" / f"{uid}.done").exists()


def try_claim(Q: Path, uid: str) -> bool:
    if is_done(Q, uid):
        return False
    try:
        fd = os.open(Q / "claims" / f"{uid}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, (owner_tag() + "\n").encode()); os.close(fd)
    return True


def _running_jobs():
    """Set of RUNNING job ids, both 'JOBID' and 'ARRAYJOB_TASK' forms. None if squeue is unavailable."""
    try:
        out = subprocess.run(["squeue", "-h", "-t", "R", "-o", "%i %A"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    s = set()
    for line in out.split():
        s.add(line.strip())
    return s


def _owner_alive(info: dict, running) -> bool:
    job = info.get("job", "none")
    if job != "none":
        if running is None:
            return True                      # cannot verify -> never steal
        return job in running or job.split("_")[0] in running and "_" not in job
    if info.get("host") == socket.gethostname():
        try:
            os.kill(int(info.get("pid", -1)), 0); return True
        except (ProcessLookupError, ValueError):
            return False
        except PermissionError:
            return True
    return True                              # other host, no job id -> cannot verify


def reclaim_stale(Q: Path, uids, min_age_s: float = 120.0) -> list:
    """Release locks of unfinished units whose owner is gone. Returns the list of released uids."""
    running = _running_jobs()
    freed = []
    for uid in uids:
        lk = Q / "claims" / f"{uid}.lock"
        if is_done(Q, uid) or not lk.exists():
            continue
        try:
            txt = lk.read_text(); age = time.time() - lk.stat().st_mtime
        except FileNotFoundError:
            continue
        if age < min_age_s:
            continue
        info = dict(kv.split("=", 1) for kv in txt.split() if "=" in kv)
        if _owner_alive(info, running):
            continue
        try:
            os.rename(lk, lk.with_name(f"{lk.name}.stale.{int(time.time())}.{os.getpid()}"))
            freed.append(uid)
        except FileNotFoundError:
            pass                              # another worker won the race
    return freed


def atomic_csv(df, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False, compression="gzip" if str(path).endswith(".gz") else None)
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    import numpy as np
    tmp = f"{path}.tmp.{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_text(path, text):
    tmp = f"{path}.tmp.{os.getpid()}"
    Path(tmp).write_text(text); os.replace(tmp, path)


def drain(Q: Path, U: list, run, log=print):
    """Claim-and-run loop with stale recovery. U is already in priority order."""
    n = 0
    while True:
        progressed = False
        for u in U:
            if try_claim(Q, u["uid"]):
                run(u); n += 1; progressed = True
        pending = [u["uid"] for u in U if not is_done(Q, u["uid"])]
        if not pending:
            break
        freed = reclaim_stale(Q, pending)
        if freed:
            log(f"reclaimed {len(freed)} stale units: {freed[:5]}")
            continue
        if not progressed:
            break                             # everything left is claimed by live workers
    return n
