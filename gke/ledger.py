"""The results ledger: one JSON file per finished run, shared through the store.

Path: results/ledger/<member>/<run_id>.json  (one file per run, so members never overwrite each other)
Each record holds the run id, kind, metrics, the full config, git commit, Kaggle/local, and time.
`python -m gke results` collects every record into results/all_results.csv.
"""
import json
import time

import pandas as pd

from gke import env
from gke.config import to_plain
from gke.log import log
from gke.resume import write_json

PREFIX = "results/ledger"


def record(store, cfg, run_id: str, kind: str, metrics: dict, extra: dict = None, push=True):
    """Write one record. push=False: the caller uploads it together with other files in one commit."""
    rel = f"{PREFIX}/{env.member()}/{run_id}.json"
    rec = {
        "run_id": run_id, "kind": kind, "member": env.member(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git": env.git_sha(), "kaggle": env.on_kaggle(), "gpus": env.n_gpus(), "profile": cfg.get("profile"),
        "metrics": metrics, "extra": extra or {}, "config": to_plain(cfg),
    }
    write_json(store.path(rel), rec)
    if push:
        store.push(rel)
    _wandb(cfg, run_id, kind, metrics)
    log(f"[ledger] recorded {run_id}")
    return rel


def has(store, run_id: str) -> bool:
    return any(f.endswith(f"/{run_id}.json") for f in _all_files(store))


def _all_files(store):
    local = [str(p.relative_to(store.root)).replace("\\", "/") for p in (store.root / PREFIX).rglob("*.json")] \
        if (store.root / PREFIX).exists() else []
    return set(local) | set(store.remote_files(PREFIX))


def collect(store) -> pd.DataFrame:
    store.pull(PREFIX)
    rows = []
    for p in (store.root / PREFIX).rglob("*.json"):
        r = json.loads(p.read_text())
        flat = {k: r[k] for k in ("run_id", "kind", "member", "time", "git", "profile")}
        flat.update({f"m.{k}": v for k, v in _flatten(r["metrics"]).items()})
        flat.update({f"x.{k}": v for k, v in _flatten(r.get("extra", {})).items()})
        rows.append(flat)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("time")
    out = store.path("results/all_results.csv")
    df.to_csv(out, index=False)
    log(f"[ledger] {len(df)} records -> {out}")
    return df


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _wandb(cfg, run_id, kind, metrics):
    key = env.secret("WANDB_API_KEY")
    if not key:
        return
    try:
        import wandb
        wandb.login(key=key, verify=False)
        run = wandb.init(project="gke-tas", name=run_id, group=kind, config=to_plain(cfg), reinit=True)
        run.log(_flatten(metrics))
        run.finish()
    except Exception as e:
        log("[ledger] wandb logging skipped:", e)
