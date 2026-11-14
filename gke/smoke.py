"""`python -m gke smoke`: the whole pipeline on tiny data with real models, each step in a fresh process
(as on Kaggle). It also kills runs on purpose and wipes the local work folder, to prove that resuming
from the shared store works. Takes ~15 min on 2x T4, longer on CPU. Uses its own folders, never the real store.

    python -m gke smoke            # everything
    python -m gke smoke --only A   # one member's part (A needs nothing; B and C need A's smoke data first)
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from gke.env import REPO_ROOT, on_kaggle

ROOT = Path("/kaggle/working/gke_smoke") if on_kaggle() else REPO_ROOT / "work_smoke"


def _run(argv, member, extra_env=None, expect_fail=False):
    e = os.environ.copy()
    e.update({"GKE_WORK": str(ROOT / "work"), "PYTHONUNBUFFERED": "1"})
    e.pop("GKE_DEADLINE", None)
    e.update(extra_env or {})
    cmd = [sys.executable, "-m", "gke", "--profile", "smoke", "--member", member,
           "--set", f"store.dir={(ROOT / 'remote').as_posix()}", *argv]
    print(f"\n>>> [{member}] python -m gke {' '.join(argv)}", flush=True)
    _check_disk(6)
    t = time.time()
    r = subprocess.run(cmd, env=e, cwd=REPO_ROOT)
    ok = (r.returncode != 0) if expect_fail else (r.returncode == 0)
    print(f"<<< {'ok' if ok else 'FAILED'} ({time.time() - t:.0f}s){' (failure expected)' if expect_fail else ''}",
          flush=True)
    if not ok:
        raise SystemExit(f"smoke step failed: {' '.join(argv)}")


def _wipe_local():
    """Simulate a brand-new Kaggle session: the local work folder is gone, only the remote store remains."""
    shutil.rmtree(ROOT / "work" / "store", ignore_errors=True)
    print(">>> local work folder wiped (simulated new session)", flush=True)


def _check_disk(min_gb=12):
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < min_gb:
        raise SystemExit(f"Only {free:.1f} GB free at {ROOT}; the smoke test needs about {min_gb} GB. Stopping.")


def _unpack_shards():
    """Turn each NNNNN.tar into a folder NNNNN/ of files, as Kaggle does when notebook output becomes a Dataset
    (the pilot reads its images that way)."""
    import tarfile
    d = ROOT / "work" / "images" / "shards"
    for tar in sorted(d.glob("*.tar")):
        out = d / tar.stem
        out.mkdir(exist_ok=True)
        with tarfile.open(tar) as tf:
            tf.extractall(out, filter="data")
        tar.unlink()
    print(f">>> shards unpacked into folders under {d}", flush=True)


def run_pilot_smoke():
    """The pilot's remaining path (stages 2a, 2b, 3) on tiny data, in its own local store: unpacked image
    folders, base-model captions mixed into Generation 0, the BERT tower, two seeds, c-stats and pilot-report."""
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    _check_disk(8)
    t0 = time.time()
    P = ["--set", "caption.gen0.alt_fraction=0.5"]
    _run(["a-urls"], "P")
    _run(["a-download"], "P")
    _run(["a-index"], "P")
    _run(["c-concepts"], "P")
    _unpack_shards()
    _run(["c-e0", "--rows", "200"], "P")
    _run(["c-sim"], "P")
    _run(["b-embed", "--encoder", "clip"], "P")
    _run(["c-bench", "--encoder", "clip"], "P")
    _run(["b-gate"], "P")
    _run([*P, "a-timing", "--images", "8", "--steps", "2"], "P")
    _run([*P, "--set", "caption.n_generations=0", "a-loop"], "P")
    _run([*P, "a-gen0-check", "--n", "6"], "P")
    _run([*P, "a-loop"], "P")
    _run([*P, "c-capmetrics", "--loop", "florence_s0"], "P")
    _run([*P, "b-batch", "--loop", "florence_s0", "--inits", "bert",
          "--strategies", "R0,R1,R4,R5,R7,R8,R10,R11,R12", "--seeds", "0,1"], "P")
    _run([*P, "c-stats"], "P")
    _run([*P, "pilot-report"], "P")
    print(f"\nPILOT SMOKE TEST PASSED in {(time.time() - t0) / 60:.1f} min. "
          "The numbers above are meaningless (tiny data); only 'it ran' matters.")
    shutil.rmtree(ROOT, ignore_errors=True)


def _data_steps():
    _run(["a-urls"], "S")
    _run(["a-download"], "S")
    _run(["a-index"], "S")
    _run(["c-concepts"], "S")
    _unpack_shards()  # the main study reads images from an unpacked Kaggle Dataset too


def run_track_smoke(track):
    """One main-study track (docs/MAIN_STUDY.md) on tiny data in a throwaway local store. Each member runs
    their own: A = information loss + generational test, B = downstream with LLaMA-3 recaptions + SigLIP,
    C = images + the preservation strategy."""
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    _check_disk(8)
    t0 = time.time()
    one = ["--set", "caption.n_generations=1", "--set", "train.generations=[1]", "--set", "train.r1_generations=[1]"]
    if track == "A":
        _run(["c-e0", "--rows", "200"], "A")
        _data_steps()
        g = ["--set", "caption.loop_name=gen_lr", "--set", "caption.finetune.lr=2.0e-5",
             "--set", "caption.gen0.alt_fraction=0.3", "--set", "caption.image_subset=16"]
        _run([*g, "a-loop"], "A")
        _run([*g, "c-capmetrics", "--loop", "gen_lr"], "A")
    elif track == "B":
        lw = ["--set", "eval.benchmarks.letitwag={kind: hf_cls, repo: bethgelab/Let-It-Wag, max_images: 16}"]
        _run(["a-urls"], "B")
        _run(["b-fuse", "--loop", "llava"], "B")
        _run([*lw, "c-bench", "--encoder", "clip"], "B")
        _run([*lw, "c-bench", "--encoder", "siglip"], "B")
        _run(["a-download"], "B")
        _run(["a-index"], "B")
        _run(["c-concepts"], "B")
        _unpack_shards()
        _run(["b-embed", "--encoder", "clip"], "B")
        _run(["b-embed", "--encoder", "siglip"], "B")
        _run([*lw, "b-batch", "--loop", "llava", "--inits", "bert,pretrained",
              "--strategies", "R0,R1,R2,R4,R5,R12,R13", "--seeds", "0,1"], "B")
        _run([*lw, "--set", "train.encoder=siglip", "b-batch", "--loop", "llava", "--inits", "bert",
              "--strategies", "R0,R1,R13", "--seeds", "0"], "B")
        _run(["c-stats"], "B")
    elif track == "C":
        _data_steps()
        _run(["b-embed", "--encoder", "clip"], "C")
        _run(["c-bench", "--encoder", "clip"], "C")
        _run([*one, "--set", "caption.gen0.alt_fraction=0.3", "a-loop"], "C")
        _run([*one, "--set", "caption.gen0.alt_fraction=0.3", "a-gen0-check", "--n", "6"], "C")
        _run([*one, "c-capmetrics", "--loop", "florence_s0"], "C")
        _run([*one, "b-fuse", "--loop", "florence_s0"], "C")
        _run([*one, "b-batch", "--loop", "florence_s0", "--inits", "bert",
              "--strategies", "R0,R1,R2,R3,R4,R5,R5b,R8,R10,R11,R12,R13", "--seeds", "0,1"], "C")
        _run([*one, "c-stats"], "C")
        mb = ROOT / "work" / "store" / "analysis" / "matched_budget.csv"
        if not mb.exists():
            raise SystemExit("smoke: c-stats wrote no analysis/matched_budget.csv")
    else:
        raise SystemExit("track must be A, B or C")
    print(f"\nTRACK {track} SMOKE TEST PASSED in {(time.time() - t0) / 60:.1f} min. "
          "The numbers above are meaningless (tiny data); only 'it ran' matters.")
    shutil.rmtree(ROOT, ignore_errors=True)


def run_smoke(only=None, fresh=False, keep=False):
    if only == "P":
        return run_pilot_smoke()
    if only in ("MA", "MB", "MC"):
        return run_track_smoke(only[1])
    if fresh:
        shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    _check_disk()
    two = {"GKE_FORCE_WORKERS": "2", "GKE_FORCE_DDP": "2"} if not _gpu_count() else {}
    t0 = time.time()
    if only in (None, "A"):
        _run(["a-urls"], "A")
        _run(["a-download"], "A")
        _run(["a-index"], "A")
    if only in (None, "A", "C"):
        _run(["c-concepts"], "C")
    if only in (None, "A"):
        _run(["a-timing", "--images", "8", "--steps", "2"], "A", two)
        # crash a caption pass after one shard, wipe the local copy, and resume from the store
        _run(["a-loop"], "A", {**two, "GKE_CRASH_AFTER_UNITS": "1"}, expect_fail=True)
        _wipe_local()
        _run(["a-loop"], "A", two)
        _run(["a-gen0-check", "--n", "6"], "A", two)
        _run(["--set", "caption.family=smolvlm", "--set", "caption.loop_name=smolvlm_s0",
              "--set", "caption.n_generations=1", "--set", "caption.max_new_tokens=12", "a-loop"], "A")
    if only in (None, "C"):
        _run(["c-e0", "--rows", "200"], "C")
        _run(["c-sim"], "C")
        _run(["c-bench", "--encoder", "clip"], "C", two)
        _run(["c-rewrite"], "C", two)
        try:
            import easyocr  # noqa: F401
            _run(["c-ocr"], "C")
        except ImportError:
            print(">>> c-ocr skipped (easyocr not installed here; it is installed on Kaggle by the setup cell)")
    if only in (None, "B"):
        _run(["b-embed", "--encoder", "clip"], "B", two)
        # crash a training run after checkpointing step 3, then resume it (fresh tag: never already done)
        tag = ["--tag", f"crashtest{int(time.time())}"]
        _run(["b-train", "--loop", "florence_s0", "--gen", "1", "--strategy", "R10", *tag], "B",
             {"GKE_CRASH_AT_STEP": "3"}, expect_fail=True)
        _wipe_local()
        _run(["b-train", "--loop", "florence_s0", "--gen", "1", "--strategy", "R10", *tag], "B")
        _run(["b-gate"], "B", two)
        _run(["b-batch", "--loop", "florence_s0"], "B", two)
        _run(["b-batch", "--loop", "llava", "--strategies", "R1,R4,R7,R12"], "B", two)
        _run(["b-embed", "--encoder", "siglip"], "B")
        _run(["--set", "train.encoder=siglip", "b-batch", "--loop", "florence_s0", "--strategies", "R1,R10",
              "--gens", "1"], "B")
    if only in (None, "C"):
        _run(["c-capmetrics", "--loop", "florence_s0"], "C")
        _run(["c-stats"], "C")
        _run(["c-handcheck"], "C")
    _run(["results"], "C")
    _run(["status"], "C")
    print(f"\nSMOKE TEST PASSED in {(time.time() - t0) / 60:.1f} min.")
    if keep:
        print(f"Outputs kept in {ROOT}")
    else:
        shutil.rmtree(ROOT, ignore_errors=True)
        print("Smoke outputs deleted to free disk space (use --keep to inspect them).")


def _gpu_count():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0
