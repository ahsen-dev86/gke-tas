"""Using both T4s.

Three patterns, all launched from the parent notebook process:
  run_sharded(argv, store, rel)  - the same command on every GPU, each takes units i::n (caption passes,
                                   embedding caches, query rewrites). The parent pushes progress.
  run_queue(jobs)                - independent jobs (e.g. training runs), one per GPU at a time.
  run_ddp(argv)                  - one training job across both GPUs with torchrun (captioner fine-tuning).
Without GPUs everything still runs (1 worker on CPU), which is how the smoke test checks the logic.
"""
import os
import subprocess
import sys
import time

from gke import env
from gke.log import log


def _env_for(gpu, worker, n_workers, no_push=True):
    e = os.environ.copy()
    e["GKE_WORKER"], e["GKE_NUM_WORKERS"] = str(worker), str(n_workers)
    if no_push:  # sharded workers write into one shared stage folder: only the parent pushes it
        e["GKE_NO_PUSH"] = "1"
    else:  # independent queue jobs write their own paths and push them themselves
        e.pop("GKE_NO_PUSH", None)
    if gpu is not None:
        e["CUDA_VISIBLE_DEVICES"] = str(gpu)
    e.setdefault("PYTHONUNBUFFERED", "1")
    return e


def worker_slice():
    """(worker index, number of workers) for the current process."""
    return int(os.environ.get("GKE_WORKER", 0)), int(os.environ.get("GKE_NUM_WORKERS", 1))


def n_slots(force=None):
    if force:
        return int(force)
    if os.environ.get("GKE_FORCE_WORKERS"):  # smoke test: 2 workers on CPU to exercise the sharding
        return int(os.environ["GKE_FORCE_WORKERS"])
    return max(1, env.n_gpus())


def run_sharded(argv, store=None, rel=None, workers=None):
    n = n_slots(workers)
    gpus = list(range(env.n_gpus())) or [None]
    procs = []
    for w in range(n):
        g = gpus[w % len(gpus)]
        log(f"[gpus] worker {w}/{n} on {'GPU ' + str(g) if g is not None else 'CPU'}: {' '.join(argv)}")
        procs.append(subprocess.Popen([sys.executable, "-m", "gke", *argv], env=_env_for(g, w, n)))
    _wait(procs, store, rel)


def run_queue(jobs, store=None, rel=None, slots=None):
    """jobs: list of argv lists. Runs len(GPUs) at a time; failed jobs are reported, not retried."""
    n = n_slots(slots)
    gpus = list(range(env.n_gpus())) or [None]
    pending, running, failed = list(jobs), {}, []
    free = list(range(n))
    while pending or running:
        while pending and free:
            slot = free.pop(0)
            argv = pending.pop(0)
            g = gpus[slot % len(gpus)]
            log(f"[queue] start on {'GPU ' + str(g) if g is not None else 'CPU'}: {' '.join(argv)}")
            running[slot] = (subprocess.Popen([sys.executable, "-m", "gke", *argv],
                                             env=_env_for(g, 0, 1, no_push=False)), argv)
        time.sleep(5)
        for slot, (p, argv) in list(running.items()):
            if p.poll() is not None:
                if p.returncode != 0:
                    failed.append(argv)
                    log(f"[queue] FAILED ({p.returncode}): {' '.join(argv)}")
                del running[slot]
                free.append(slot)
    if failed:
        log(f"[queue] {len(failed)} job(s) failed; rerun the batch command to retry them.")
    return failed


def run_ddp(argv, store=None, rel=None):
    n = int(os.environ.get("GKE_FORCE_DDP", env.n_gpus()))  # smoke test: 2 CPU ranks over gloo
    e = os.environ.copy()
    e["GKE_NO_PUSH"] = "1" if n >= 2 else e.get("GKE_NO_PUSH", "0")
    if n >= 2 and os.name == "nt":
        log("[gpus] Windows build of torch has no gloo/NCCL: running one process (DDP is tested on Kaggle)")
        n = 1
    if n >= 2:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}",
               "-m", "gke", *argv]
    else:
        cmd = [sys.executable, "-m", "gke", *argv]
    log(f"[gpus] DDP x{max(n, 1)}: {' '.join(argv)}")
    _wait([subprocess.Popen(cmd, env=e)], store, rel)


def _wait(procs, store, rel):
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(20)
            if store and rel:
                store.maybe_push(rel)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        if store and rel:
            store.push(rel)
    bad = [p.returncode for p in procs if p.returncode != 0]
    if bad:
        raise RuntimeError(f"{len(bad)} worker(s) failed (exit codes {bad}); see the log above. "
                           f"Rerun the same command: finished units are kept.")
