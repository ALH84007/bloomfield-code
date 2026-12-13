"""
scripts/run.py -- run every model at its valid C1-C4 configs, multi-seed, batch-parallel.

Runs every model at its VALID configs (heterogeneous per model), multi-seed for the
stochastic ones, batch-parallel across 2 GPUs + a small CPU pool for the deterministic
models. Logs to outputs/train_logs/{name}.log; prints a summary at the end.

  python scripts/run.py --dry-run           # list jobs, do nothing
  python scripts/run.py                      # run: 2 GPU-concurrent + 3 CPU-concurrent
  python scripts/run.py --seeds 1 2 3        # override seeds
  python scripts/run.py --only perceiver mmgn pristi   # subset

Registry note: configs=None means the script has no --config (single fixed config);
seedable=False means no --seed (deterministic / no RNG arg) -> run once, no seed suffix.
"""
from __future__ import annotations
import argparse, fcntl, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = Path(os.environ.get("SCENE_OUT", str(ROOT / "outputs")))
LOG = OUT / "train_logs"
LOG.mkdir(parents=True, exist_ok=True)
PY = sys.executable
SEEDS_DEFAULT = [1, 2, 3]   # sequential; uniform preds naming (_s1/_s2/_s3), no special-cased seed

# --- FAIR training budget (guarantee convergence, comparable across models) ---
# Uniform generous epoch cap so no model is starved by a low cap (was 40..200);
# early-stopping + restore-best (already in every loop) governs actual stopping.
EPOCHS = 120    # was 200: a ceiling only (best-val observed <=31); lowered to hard-cap any
                # non-early-stopping model. Fair (uniform across models/lakes); early stop still governs.
PATIENCE = 10   # was 15; best-val epoch observed <=31, patience 10 still captures it, caps the tail
FAIR_TRAIN = {"unet","fno","unet0","fno0","perceiver",
              "ggnet","mmgn","pristi","darkfarseer","imputeformer","vnnet",
              "diffrecon","sda","fm"}
HAS_PATIENCE = {"unet","fno","unet0","fno0","perceiver","vnnet","fm","diffrecon","sda","pristi"}
# Diffusion early-stops on a (noisier) self-supervised / native loss, so it gets a slightly larger
# uniform patience than the non-diffusion val-loss models. Plateau-triggered + restore-best, so a
# still-improving model is never cut — this only skips wasted post-convergence epochs. Uniform
# across ALL diffusion (fm/diffrecon/sda/pristi) for a consistent, fair protocol.
DIFFUSION = {"diffrecon", "pristi", "sda", "fm"}
DIFFUSION_PATIENCE = 15
# pure-I/O speedup (does NOT change model/loss/batch/seed/epochs -> fairness untouched):
# feed the CPU-bound per-sample __getitem__ (mmap + log1p + normalise) with more workers.
NUM_WORKERS = 8    # was 12; lowered so higher per-gpu concurrency doesn't spawn too many loader procs
HAS_WORKERS = {"unet","fno","unet0","fno0","perceiver","fm"}

# key: (script, configs|None, extra_args, kind{gpu,cpu}, seedable)
REG = {
    # --- field CNN / operator / attention: --config C1-C4, --seed, GPU ---
    "unet":       ("run_unet_grad.py", ["C1","C2","C3","C4"], ["--lambda-grad","0.5"], "gpu", True),
    "fno":        ("run_fno.py",       ["C1","C2","C3","C4"], ["--lambda-grad","0.5"], "gpu", True),
    # λ_grad=0 ablation (structure loss OFF) — isolates the 2-satellite gradient loss's net effect.
    # Only at C2/C3 (where structure loss is active); C1 has no satellite so λ has no effect.
    "unet0":      ("run_unet_grad.py", ["C2","C3"], ["--lambda-grad","0"], "gpu", True),
    "fno0":       ("run_fno.py",       ["C2","C3"], ["--lambda-grad","0"], "gpu", True),
    "perceiver":  ("run_perceiver.py", ["C1","C2","C3","C4"], [], "gpu", True),
    # --- fusion GNN (station x satellite), --seed, GPU ---
    "ggnet":      ("run_ggnet.py",     ["C1","C2","C3"], [], "gpu", True),   # C1 CHL / C2 +GOCI / C3 +OLCI
    "mmgn":       ("run_mmgn.py",      ["C1","C2","C3"], ["--device","cuda"], "gpu", True),
    "vnnet":      ("run_vnnet.py",     ["C2","C3"], ["--device","cuda"], "gpu", True),   # LGVNFM CNN x graph fusion
    # --- generative / diffusion, --seed, GPU ---
    "diffrecon":  ("run_diffrecon.py", ["C2","C3"], ["--device","cuda"], "gpu", True),   # conditional DDPM field reconstruction
    "pristi":     ("run_pristi.py",    ["C1","C2","C3"], ["--device","cuda"], "gpu", True),  # station-diffusion imputation (9-node, small): on GPU -- CPU sampling was ~40h/job over the test scenes
    "sda":        ("run_sda.py",       ["C2","C3"], ["--device","cuda"], "gpu", True),   # score-based data assimilation
    "fm":         ("run_fm.py",        ["C2","C3"], [], "gpu", True),   # rectified flow matching (C2=GOCI, C3=+OLCI)
    # --- recent imputer baselines (native station config), --seed, GPU ---
    "darkfarseer":("run_darkfarseer.py",  None, [], "gpu", True),
    "imputeformer":("run_imputeformer.py",None, ["--device","cuda"], "gpu", True),
    # --- classical / graph-kriging / assimilation anchors ---
    "ignnk":      ("run_ignnk.py",     None, ["--device","cpu"], "cpu", True),   # official IGNNK (D_GCN), C1
    "ignnk_sat":  ("run_ignnk_sat.py", ["C2","C3"], ["--device","cpu"], "cpu", True),   # same D_GCN + satellite node features
    "spatial":    ("run_spatial.py",   None, [], "cpu", False),   # climatology / IDW / ordinary kriging
    "gp":         ("run_gp.py",        None, [], "cpu", False),   # Gaussian-process kriging (+ regression-kriging C3)
    "da":         ("da_baseline.py",   None, [], "cpu", False),   # official DAPPER EnKF assimilation
}

# diffusion UNets need ~24GB; every other model is light (~3-8GB). Used to (a) schedule light jobs
# FIRST so quick results land early and the slow diffusion tail runs last, and (b) gate each job by
# its OWN VRAM footprint so light jobs pack onto a card with only a few GB free (e.g. one shared with
# another user) while heavy jobs wait for a card with >= --min-free-mb. Lets BOTH GPUs get used.
HEAVY = {"diffrecon", "sda", "fm"}
# TINY: graph/station models measured at ~1-3GB (vnnet 0.85, ggnet/mmgn/darkfarseer/
# imputeformer ~1-3). They get a SMALLER VRAM gate (--tiny-free-mb) so they pack into a card with
# only a few GB free (e.g. a GPU nearly full for another user) that the light field-CNN gate rejects.
TINY = {"ggnet", "mmgn", "vnnet", "darkfarseer", "imputeformer", "pristi"}

def _model_key(name):        # "diffrecon_C3_s1" -> "diffrecon";  "unet_C2_s1" -> "unet"
    return name.split("_", 1)[0]


def build_jobs(keys, seeds):
    jobs = []
    for k in keys:
        script, configs, extra, kind, seedable = REG[k]
        cfgs = configs if configs else [None]
        ss = seeds if seedable else [None]
        for c in cfgs:
            for s in ss:
                name = k + (f"_{c}" if c else "") + (f"_s{s}" if s is not None else "")
                cmd = [PY, str(ROOT / "scripts" / script)]
                if c:
                    cmd += ["--config", c]
                if seedable:
                    cmd += ["--seed", str(s)]
                cmd += extra
                if k in FAIR_TRAIN:                       # uniform fair budget
                    cmd += ["--epochs", str(EPOCHS)]
                    if k in HAS_PATIENCE:
                        p = DIFFUSION_PATIENCE if k in DIFFUSION else PATIENCE
                        cmd += ["--patience", str(p)]
                if k in HAS_WORKERS:                      # pure-I/O speedup
                    cmd += ["--num-workers", str(NUM_WORKERS)]
                jobs.append((name, cmd, kind))
    # headline two-satellite C3 config first (stable). Heavy-vs-light GPU routing is decided at
    # DISPATCH (each card pulls the heaviest job it can fit), so diffusion (big card) and light
    # (a card nearly full for another user) run CONCURRENTLY instead of in two serial phases.
    jobs.sort(key=lambda j: 0 if "_C3" in j[0] else 1)
    return jobs


MAX_CONSEC_FAIL = 6   # halt if this many jobs fail in a row (systemic cause, e.g. OOM)


_CRASH_SIGS = ("Traceback (most recent call last)", "CUDA out of memory", "OutOfMemoryError")


def _output_ok(name: str) -> bool:
    """rc==0 is the primary success signal; here we only VETO it if the log shows a clear
    crash signature (some scripts save preds silently without printing 'Saved', so we must
    NOT require a save sentinel -- that caused false failures). Trust rc==0 unless it crashed."""
    try:
        txt = (LOG / f"{name}.log").read_text(errors="ignore")
    except OSError:
        return True   # can't read log -> trust the rc==0 the caller already checked
    return not any(sig in txt for sig in _CRASH_SIGS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=2, help="number of physical GPUs (uses indices 0..gpus-1)")
    ap.add_argument("--gpu-ids", default="", help="comma-separated physical GPU indices to use INSTEAD of "
                    "0..gpus-1 (e.g. '1' to pin to GPU1 only, avoiding a volatile GPU another user owns).")
    ap.add_argument("--per-gpu", type=int, default=1,
                    help="MAX jobs packed per physical GPU. Models here are small (~3-8GB), so on a "
                         "95GB H100 you can raise this to pack many jobs and hold tens of GB. Combine "
                         "with --min-free-mb to pack safely on a SHARED GPU (only launches when there "
                         "is enough free VRAM, so it coexists with other users without OOM).")
    ap.add_argument("--min-free-mb", type=int, default=0,
                    help="memory-aware launching: only start a HEAVY (diffusion) GPU job on a card with "
                         "at least this much FREE VRAM (MB). 0 = off (fixed packing). Set to a heavy "
                         "job's footprint (~24000 for the diffusion UNets) so jobs grab free memory "
                         "without OOMing.")
    ap.add_argument("--light-free-mb", type=int, default=8000,
                    help="per-job gating: LIGHT (non-diffusion field-CNN) jobs need this much free VRAM, so "
                         "they pack onto a card with just a few GB free (e.g. one shared with another "
                         "user) while heavy diffusion jobs wait for --min-free-mb -> uses BOTH GPUs.")
    ap.add_argument("--tiny-free-mb", type=int, default=4000,
                    help="per-job gating for the TINY graph/station models (~1-3GB): a still-smaller gate "
                         "so they squeeze into a card nearly full for another user (a few GB free) that the "
                         "light field-CNN gate would reject. Keep a small margin above their real peak.")
    ap.add_argument("--settle", type=float, default=25.0,
                    help="seconds to leave a GPU alone after launching on it, so a heavy job's VRAM "
                         "registers before the next launch there (prevents over-packing / OOM cascades).")
    ap.add_argument("--cpu-slots", type=int, default=3)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_DEFAULT)
    ap.add_argument("--only", nargs="+", default=list(REG), choices=list(REG))
    ap.add_argument("--lock-name", default=".orchestrator.lock",
                    help="lock file basename. Use a DISTINCT name only to run a 2nd instance "
                         "for a DISJOINT --only model set (no shared ckpt/preds) alongside a "
                         "running orchestrator; otherwise keep the default single-instance lock.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore outputs/train_logs/*.done markers and rerun everything")
    a = ap.parse_args()

    jobs = build_jobs(a.only, a.seeds)
    if not a.no_resume:                       # resume: skip jobs already marked complete
        kept = [j for j in jobs if not (LOG / f"{j[0]}.done").exists()]
        n_skip = len(jobs) - len(kept)
        if n_skip:
            print(f"[resume] skipping {n_skip} jobs with a .done marker; {len(kept)} left")
        jobs = kept
    gpu_q = [j for j in jobs if j[2] == "gpu"]
    cpu_q = [j for j in jobs if j[2] == "cpu"]
    print(f"{len(jobs)} jobs = {len(gpu_q)} GPU + {len(cpu_q)} CPU "
          f"({a.gpus} GPU-concurrent, {a.cpu_slots} CPU-concurrent)")
    for name, cmd, kind in jobs:
        print(f"  [{kind}] {name:26s} {' '.join(cmd[2:])}")
    if a.dry_run:
        return

    # P2: single-instance lock — a second concurrent orchestrator would duplicate jobs
    # and race on shared ckpt paths. Advisory flock auto-releases if this process dies.
    lock_fh = open(LOG / a.lock_name, "w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[abort] another run.py orchestrator holds {a.lock_name}. "
              f"Not starting a 2nd instance on the same lock.", flush=True)
        return
    lock_fh.write(f"pid {os.getpid()}\n"); lock_fh.flush()

    # thread cap: torch/BLAS default to ALL cores per PROCESS; with several concurrent jobs that
    # oversubscribes the box (load >> ncores) and starves every job — including GPU jobs' data
    # loaders — which is the classic "fast server but no progress". Cap each job's intra-op threads
    # to a fair share so the total across all concurrent slots stays within the physical core count.
    _nproc = os.cpu_count() or 8
    _slots = max(1, a.gpus * a.per_gpu + a.cpu_slots)     # worst-case concurrent jobs
    _job_threads = str(max(2, _nproc // _slots))
    print(f"[threads] {_nproc} cores / {_slots} max concurrent slots "
          f"-> OMP/MKL_NUM_THREADS={_job_threads} per job (no oversubscription)", flush=True)

    def launch(name, cmd, dev):
        lf = open(LOG / f"{name}.log", "w")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": dev,
               "OMP_NUM_THREADS": _job_threads, "MKL_NUM_THREADS": _job_threads,
               "OPENBLAS_NUM_THREADS": _job_threads, "NUMEXPR_NUM_THREADS": _job_threads,
               "VECLIB_MAXIMUM_THREADS": _job_threads,
               # expandable segments: the caching allocator otherwise RESERVES ~2x a job's true
               # allocation in large segments (a 24GB diffusion job holds ~45GB reserved), so 3 heavy
               # jobs fragment a 93GB card into an OOM. This lets reserved track allocated closely so
               # per-gpu packing fits (PyTorch's own recommendation in the OOM message).
               "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        print(f"[launch dev={dev or 'cpu'}] {name} pid {p.pid}", flush=True)
        return (name, p, lf)

    def _gpu_free_mb(dev):
        """Free VRAM (MB) on physical GPU `dev`; huge number if unqueryable (don't block)."""
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", dev],
                text=True, timeout=10)
            return int(out.strip().splitlines()[0])
        except Exception:
            return 10 ** 9

    running  = {}                                     # key -> (name, Popen, logfile, dev)  dev="" for CPU
    gpu_list = [g.strip() for g in a.gpu_ids.split(",") if g.strip()] or [str(i) for i in range(a.gpus)]
    print(f"[gpus] using physical GPU(s): {gpu_list}", flush=True)
    gpu_jobs = {d: 0 for d in gpu_list}               # physical GPU -> live job count
    last_launch = {d: 0.0 for d in gpu_list}          # per-GPU launch time (settle cooldown)
    cpu_used = 0
    done, failed = [], []
    consec_fail = 0
    total = len(jobs)
    t_start = last_hb = time.time()

    while gpu_q or cpu_q or running:
        # GPU dispatch: at most one launch per GPU per cycle (so freshly-claimed VRAM registers
        # before the next check), preferring the card with the most free memory that has room
        # (< --per-gpu jobs) and clears --min-free-mb. On a shared box this grabs free VRAM as it
        # appears and packs many jobs (tens of GB) without ever OOMing against other users.
        if gpu_q:
            free = ({d: _gpu_free_mb(d) for d in gpu_jobs} if a.min_free_mb > 0
                    else {d: 10 ** 9 for d in gpu_jobs})
            now = time.time()
            for dev in sorted(gpu_jobs, key=lambda d: free[d], reverse=True):
                if gpu_jobs[dev] >= a.per_gpu:
                    continue
                # settle cooldown: after a launch, leave this GPU alone until its VRAM registers,
                # so a heavy job (~24GB allocated over several seconds) is not over-packed against.
                if gpu_jobs[dev] > 0 and now - last_launch[dev] < a.settle:
                    continue
                # per-job gate + concurrent diffusion/light: among QUEUED jobs that fit this card's
                # free VRAM (heavy diffusion needs --min-free-mb, light only --light-free-mb), take the
                # HEAVIEST. So the big card runs the long-pole diffusion while a card nearly full for
                # another user still runs light jobs -> both GPUs busy at once, not in two serial phases.
                cand = []
                for qi, (nm, _c, _k) in enumerate(gpu_q):
                    mk = _model_key(nm)
                    need = (a.min_free_mb if mk in HEAVY
                            else a.tiny_free_mb if mk in TINY
                            else a.light_free_mb)
                    if a.min_free_mb == 0 or free[dev] >= need:
                        cand.append(qi)
                if not cand:
                    continue
                pick = min(cand, key=lambda qi: (0 if _model_key(gpu_q[qi][0]) in HEAVY else 1, qi))
                name, cmd, _ = gpu_q.pop(pick)
                gpu_jobs[dev] += 1
                last_launch[dev] = now
                running[("gpu", name)] = (*launch(name, cmd, dev), dev)
        while cpu_used < a.cpu_slots and cpu_q:
            name, cmd, _ = cpu_q.pop(0)
            cpu_used += 1
            running[("cpu", name)] = (*launch(name, cmd, ""), "")
        time.sleep(5)
        # heartbeat: so long-running jobs don't leave the console silent
        if time.time() - last_hb >= 120:
            el = int(time.time() - t_start)
            gpu_state = " ".join(f"g{d}:{c}" for d, c in gpu_jobs.items())
            print(f"[hb {el//3600:d}h{el%3600//60:02d}m] {len(done)+len(failed)}/{total} done "
                  f"| {len(running)} running [{gpu_state} cpu:{cpu_used}] | queue g{len(gpu_q)}/c{len(cpu_q)}",
                  flush=True)
            last_hb = time.time()
        for slot, (name, p, lf, dev) in list(running.items()):
            if p.poll() is not None:
                lf.close()
                ok = p.returncode == 0 and _output_ok(name)      # P2.2: verify output exists
                if ok:
                    (LOG / f"{name}.done").touch()               # resume marker
                    done.append(name); consec_fail = 0
                else:
                    failed.append(name); consec_fail += 1
                    if p.returncode == 0:
                        print(f"[WARN {name}] rc=0 but no output detected -> NOT marked done", flush=True)
                tag = "ok" if ok else f"FAIL(rc={p.returncode})"
                print(f"[done {name}] {tag}  ({len(done)+len(failed)}/{total})", flush=True)
                del running[slot]
                if slot[0] == "gpu":
                    gpu_jobs[dev] -= 1
                else:
                    cpu_used -= 1
                if consec_fail >= MAX_CONSEC_FAIL:               # P2.3: circuit-breaker
                    print(f"\n!! {consec_fail} consecutive failures (likely OOM/systemic). "
                          f"Halting to avoid burning the queue on failures.\n"
                          f"   Fix the cause (raise --min-free-mb or lower --per-gpu) and re-run; "
                          f"resume skips completed jobs.", flush=True)
                    for _s, (_nm, _pp, _lf, _d) in list(running.items()):
                        _pp.kill(); _lf.close()
                    print(f"=== Halted: {len(done)} ok, {len(failed)} failed ===")
                    return

    print(f"\n=== lake batch complete: {len(done)} ok, {len(failed)} failed ===")
    if failed:
        print("FAILED:", ", ".join(sorted(failed)), "-> see outputs/train_logs/<name>.log")


if __name__ == "__main__":
    main()
