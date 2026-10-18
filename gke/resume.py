"""Crash-safe progress: work units with done-markers, atomic writes, checkpoints, a time budget.

Pattern used by every long stage:

    stage = Stage(store, "captions/florence_s0/gen1/plain", budget)
    for unit in stage.todo(all_units):        # skips units finished in any earlier session
        ...write the unit's output with atomic_write...
        stage.done(unit)                      # marker + periodic push to the remote store
        if stage.out_of_time(): break         # leave before Kaggle kills the session
    stage.finish()                            # final push

If the session dies, rerunning the same command pulls the stage folder back and continues.
"""
import json
import os
import signal
import time
from pathlib import Path

from gke.log import log


class Budget:
    """Wall-clock budget. The first process sets GKE_DEADLINE so worker processes share the same end time."""

    def __init__(self, hours: float):
        if os.environ.get("GKE_DEADLINE"):
            self.deadline = float(os.environ["GKE_DEADLINE"])
        else:
            self.deadline = time.time() + float(hours) * 3600
            os.environ["GKE_DEADLINE"] = str(self.deadline)

    def left(self) -> float:
        return self.deadline - time.time()

    def expired(self, margin_min: float = 0) -> bool:
        return self.left() < margin_min * 60


def atomic_write(path: Path, write_fn):
    """write_fn(tmp_path) writes the file; it only appears under its real name when complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    for i in range(20):  # Windows: the file may be open for a moment by a concurrent upload
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.5 * (i + 1))
    os.replace(tmp, path)


def write_json(path: Path, obj):
    atomic_write(path, lambda t: Path(t).write_text(json.dumps(obj, indent=2, default=str)))


class Stage:
    def __init__(self, store, rel: str, budget: Budget, margin_min: float = 15, pull: bool = True):
        self.store, self.rel, self.budget, self.margin = store, rel.rstrip("/"), budget, margin_min
        if pull:  # workers skip this: the parent already pulled
            store.pull(self.rel)
        self.dir = store.path(self.rel + "/_x").parent
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "_done").mkdir(exist_ok=True)
        _install_sigterm(self)

    def is_done(self, unit) -> bool:
        return (self.dir / "_done" / f"{unit}.json").exists()

    def todo(self, units):
        units = list(units)
        left = [u for u in units if not self.is_done(u)]
        log(f"[{self.rel}] {len(units) - len(left)}/{len(units)} units already done")
        return left

    def done(self, unit, info=None):
        write_json(self.dir / "_done" / f"{unit}.json", {"t": time.time(), **(info or {})})
        self.store.maybe_push(self.rel)
        self._n_done = getattr(self, "_n_done", 0) + 1
        crash = os.environ.get("GKE_CRASH_AFTER_UNITS")  # smoke test only: simulate a lost session
        if crash and self._n_done >= int(crash):
            log(f"[resume] simulated crash after {self._n_done} unit(s)")
            os._exit(1)

    def out_of_time(self) -> bool:
        if self.budget.expired(self.margin):
            log(f"[{self.rel}] time budget nearly used; saving and stopping. Rerun the same command to continue.")
            return True
        return False

    def complete(self) -> bool:
        return (self.dir / "_COMPLETE").exists()

    def finish(self, complete: bool, info=None):
        if complete:
            write_json(self.dir / "_COMPLETE", {"t": time.time(), **(info or {})})
        self.store.push(self.rel)


_ACTIVE = []


def _install_sigterm(stage):
    """Kaggle sends SIGTERM shortly before it stops a session: push what we have."""
    _ACTIVE.append(stage)
    if len(_ACTIVE) > 1:
        return

    def handler(signum, frame):
        log("[resume] SIGTERM received: pushing progress")
        for s in _ACTIVE:
            try:
                s.store.push(s.rel)
            except Exception as e:
                log("[resume] push failed:", e)
        raise SystemExit(143)

    try:
        signal.signal(signal.SIGTERM, handler)
    except (ValueError, AttributeError):  # not in main thread / unsupported platform
        pass


class Checkpointer:
    """Latest-only training checkpoint: saved every `every_min` minutes and at exit, pushed to the store."""

    def __init__(self, store, rel: str, every_min: float):
        self.store, self.rel, self.every = store, rel, float(every_min) * 60
        self.last = time.time()

    def load(self):
        import torch
        p = self.store.pull(self.rel)
        if p and p.exists():
            log(f"[ckpt] resuming from {self.rel}")
            return torch.load(p, map_location="cpu", weights_only=False)
        return None

    def save(self, state: dict, force=False):
        import torch
        if not force and time.time() - self.last < self.every:
            return
        atomic_write(self.store.path(self.rel), lambda t: torch.save(state, t))
        self.store.push(self.rel)
        self.last = time.time()
        log(f"[ckpt] saved step {state.get('step')}")
