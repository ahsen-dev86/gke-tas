"""Renders every figure from SYNTHETIC results (no GPU): python tests/test_figures.py [out_dir]
The numbers are made up to have the expected shape; only the plotting code is being tested."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(out=None):
    d = Path(out or tempfile.mkdtemp())
    os.environ["GKE_WORK"] = str(d / "work")
    os.environ["GKE_MEMBER"] = "B"
    from gke.config import load
    from gke.store import Store
    cfg = load("smoke", [f"store.dir={(d / 'remote').as_posix()}"])
    store = Store(cfg)
    rng = np.random.default_rng(0)
    led = store.root / "results/ledger"

    def rec(member, rid, kind, metrics, extra):
        p = led / member / f"{rid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"run_id": rid, "kind": kind, "member": member, "time": "2026-11-01 00:00:00",
                                 "git": "test", "profile": "test", "metrics": metrics, "extra": extra}))

    sl = {"entity": 0.62, "rare": 0.55, "number": 0.48, "common": 0.80}
    rec("B", "gen0__g0__R0", "train", {"alt": {k: {"R@5": v} for k, v in sl.items()},
                                        "template": {"all": {"R@5": 0.5}}}, {"strategy": "R0", "gen": 0, "loop": "gen0"})
    drop = {"entity": 0.06, "rare": 0.045, "number": 0.03, "common": 0.004}
    for g in range(1, 6):
        rec("B", f"florence_s0__g{g}__R1", "train",
            {"alt": {k: {"R@5": v - drop[k] * g + rng.normal(0, .003)} for k, v in sl.items()},
             "template": {"all": {"R@5": 0.5 - 0.04 * g}}}, {"strategy": "R1", "gen": g, "loop": "florence_s0"})
        for mode, e in (("plain", 0.30 * 0.7 ** g), ("anchored", 0.93 - 0.01 * g)):
            rec("A", f"cap{g}{mode}", "capmetrics", {"entity_retention": e, "rare_noun_retention": e * 1.4 if e < .5 else e - .1},
                {"loop": "florence_s0", "gen": g, "mode": mode})
    words = {"R3": 0.1, "R4": 0.5, "R5": 2.1, "R5b": 5.3, "R7": 0.6, "R8": 2.8, "R10": 3.2, "R11": 3.1, "R12": 2.8, "R2": 3.0}
    recov = {"R3": .05, "R4": .2, "R5": .45, "R5b": .7, "R7": .42, "R8": .5, "R10": .78, "R11": .58, "R12": .44, "R2": .35}
    rows = []
    for s, w in words.items():
        r = {"loop": "florence_s0", "gen": 5, "strategy": s, "alt_words_per_image": w}
        for k, f in (("alt.entity", 1.1), ("alt.rare", 1.0), ("alt.number", .8), ("template.all", 1.0), ("alt.common", .3)):
            r[f"rec.{k}.R@5"] = recov[s] * f + rng.normal(0, .03)
        rows.append(r)
    (store.root / "analysis").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(store.root / "analysis/recovery.csv", index=False)
    sim = [{"condition": c, "rho": r, "advantage": a * f}
           for c, f in (("base", 1), ("m_var", .6), ("noisy", .2), ("shared", .95))
           for r, a in ((.01, .06), (.05, .29), (.2, .2))]
    pd.DataFrame(sim).to_csv(store.root / "analysis/sim.csv", index=False)

    from gke.analysis.figures import run
    run(cfg, store)
    figs = sorted((store.root / "figures").glob("*.png"))
    assert len(figs) == 5, figs
    print("ok  5 figures:", *[f.name for f in figs])
    return store.root / "figures"


if __name__ == "__main__":
    print(main(sys.argv[1] if len(sys.argv) > 1 else None))
