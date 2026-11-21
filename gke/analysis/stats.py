"""Members B and C: turning ledger records into decisions and paper numbers.

gate_report  (B, week 2)  text-encoder gate + learning floor m_hat -> analysis/encoder_gate.json, m_hat.json
stats        (C)          recovery per strategy and knowledge type; paired cluster-bootstrap comparisons with
                          Holm correction -> analysis/recovery.csv, analysis/comparisons.csv
handcheck    (C)          300 anchors stratified by frequency bin -> handcheck/anchors.csv
"""
import json

import numpy as np
import pandas as pd

from gke import ledger
from gke.log import log
from gke.resume import write_json


def _train_df(store):
    df = ledger.collect(store)
    if not len(df):
        return df
    df = df[df["kind"] == "train"]
    if "x.tag" in df:  # tagged runs (style check, crash tests) are side analyses, never part of the main statistics
        df = df[df["x.tag"].fillna("").astype(str).isin(["", "nan"])]
    return df.copy()


def _per_concept(store, rid):
    p = store.pull(f"runs/{rid}/per_concept.parquet")
    return pd.read_parquet(p) if p else pd.DataFrame()


def gate_report(cfg, store, loop="llava", gen=1):
    """For each text init: R0-R1 gap on tail slices and how many frequency bins R0 has above chance."""
    df = _train_df(store)
    out = {}
    if not len(df) or "x.strategy" not in df:
        log("[b-gate] no training runs in the ledger yet")
        return {}
    for init in ("pretrained", "bert", "scratch"):
        r0 = df[(df["x.strategy"] == "R0") & (df["x.text_init"] == init)]
        r1 = df[(df["x.strategy"] == "R1") & (df["x.text_init"] == init) & (df["x.gen"] == gen) & (df["x.loop"] == loop)]
        if not len(r0) or not len(r1):
            continue
        g = lambda d, c: float(d[c].astype(float).mean()) if c in d else float("nan")
        gap_t = g(r0, "m.template.entity.R@5") - g(r1, "m.template.entity.R@5")
        gap_a = g(r0, "m.alt.entity.R@5") - g(r1, "m.alt.entity.R@5")
        if np.isnan(gap_t) and np.isnan(gap_a):  # no entities in the test set: fall back to rare nouns
            gap_a = g(r0, "m.alt.rare.R@5") - g(r1, "m.alt.rare.R@5")
        pc = _per_concept(store, r0.iloc[-1]["run_id"])
        n_test = int(cfg.data.n_test)
        bins_above, m_hat = 0, None
        if len(pc):
            for b, gg in pc.groupby("bin"):
                chance = 5 / max(1, n_test - gg["n_test"].mean())
                if gg["hit@5"].mean() > max(0.05, 3 * chance):
                    bins_above += 1
                    m_hat = m_hat if m_hat is not None else float(2 ** b)
        out[init] = {"gap_template_entity_R5": gap_t, "gap_alt_entity_R5": gap_a,
                     "bins_above_chance": bins_above, "bins_total": int(pc["bin"].nunique()) if len(pc) else 0,
                     "m_hat": m_hat}
    choice = None
    p = out.get("pretrained")
    if p and np.nanmax([p["gap_template_entity_R5"], p["gap_alt_entity_R5"], -1]) * 100 >= 1:
        choice = "pretrained"
    else:
        for init in ("bert", "scratch"):
            o = out.get(init)
            if o and o["bins_total"] and o["bins_above_chance"] >= 0.5 * o["bins_total"]:
                choice = init
                break
    res = {"by_init": out, "chosen_text_init": choice}
    if choice is None:
        log("[b-gate] NO DECISION: no text tower met the rule (see by_init). Look at the numbers with member C "
            "before choosing; do not run TAS until analysis/m_hat.json exists.")
    write_json(store.path("analysis/encoder_gate.json"), res)
    store.push("analysis/encoder_gate.json")
    if choice and out[choice]["m_hat"]:
        write_json(store.path("analysis/m_hat.json"), {"m_hat": out[choice]["m_hat"], "from": choice})
        store.push("analysis/m_hat.json")
    log(f"[b-gate] {json.dumps(res, indent=1, default=str)}")
    return res


def _bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, col="hit@5", n=1000, seed=0):
    """Paired cluster bootstrap over concepts (each concept keeps all its test images)."""
    m = a[["concept", col]].merge(b[["concept", col]], on="concept", suffixes=("_a", "_b"))
    if not len(m):
        return None
    d = (m[f"{col}_a"] - m[f"{col}_b"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "p": float(max(p, 1 / n)), "n_concepts": int(len(d))}


PAIRS = [("R10", "R11"), ("R7", "R4"), ("R10", "R12"), ("R10", "R8"), ("R7", "R5"), ("R10", "R5b"), ("R11", "R4")]


def run_stats(cfg, store):
    df = _train_df(store)
    if not len(df):
        log("[c-stats] no training runs in the ledger yet")
        return
    key = ["x.loop", "x.gen", "x.encoder", "x.text_init", "x.seed"]
    metric_cols = [c for c in df.columns if c.startswith("m.") and c.endswith("R@5")]
    rows = []
    for (loop, gen, enc, init, seed), g in df.groupby(key):
        r0 = df[(df["x.strategy"] == "R0") & (df["x.encoder"] == enc) & (df["x.text_init"] == init)]
        same = r0[pd.to_numeric(r0["x.seed"], errors="coerce") == pd.to_numeric(seed, errors="coerce")]
        r0 = same if len(same) else r0  # the R0 of the same seed when it exists
        r1 = g[g["x.strategy"] == "R1"]
        if not len(r0) or not len(r1):
            continue
        for _, r in g.iterrows():
            rec = {"loop": loop, "gen": gen, "encoder": enc, "text_init": init, "seed": seed,
                   "strategy": r["x.strategy"], "alt_words_per_image": r.get("x.alt_words_per_image")}
            for c in metric_cols:
                num = lambda v: float(pd.to_numeric(v, errors="coerce"))  # keeps 0.0 (an `or` would turn it into NaN)
                s, lo, hi = num(r[c]), num(r1[c].iloc[0]), num(r0[c].iloc[0])
                rec[c] = s
                rec["rec." + c[2:]] = (s - lo) / (hi - lo) if abs(hi - lo) > 1e-6 else np.nan
            rows.append(rec)
    rec = pd.DataFrame(rows)
    rec.to_csv(store.path("analysis/recovery.csv"), index=False)
    store.push("analysis/recovery.csv")
    mb = matched_budget(rec)
    if len(mb):
        mb.to_csv(store.path("analysis/matched_budget.csv"), index=False)
        store.push("analysis/matched_budget.csv")

    comps = []
    for (loop, gen, enc, init, seed), g in df.groupby(key):
        ids = dict(zip(g["x.strategy"], g["run_id"]))
        for a, b in PAIRS:
            if a in ids and b in ids:
                r = _bootstrap_diff(_per_concept(store, ids[a]), _per_concept(store, ids[b]))
                if r:
                    comps.append({"loop": loop, "gen": gen, "encoder": enc, "text_init": init, "seed": seed,
                                  "a": a, "b": b, **r})
    comp = pd.DataFrame(comps)
    if len(comp):  # Holm correction within each (loop, gen, encoder, init, seed) family
        comp["p_holm"] = np.nan
        for _, idx in comp.groupby(["loop", "gen", "encoder", "text_init", "seed"]).groups.items():
            p = comp.loc[idx, "p"].to_numpy()
            order = np.argsort(p)
            adj = np.maximum.accumulate([(len(p) - i) * p[j] for i, j in enumerate(order)])
            comp.loc[np.array(idx)[order], "p_holm"] = np.minimum(1, adj)
        comp["significant"] = (comp["p_holm"] < 0.05) & ((comp["lo"] > 0) | (comp["hi"] < 0))
    comp.to_csv(store.path("analysis/comparisons.csv"), index=False)
    store.push("analysis/comparisons.csv")
    log(f"[c-stats] {len(rec)} recovery rows, {len(comp)} paired comparisons -> analysis/")
    return rec, comp


RANDOM_CURVE = ("R1", "R3", "R4", "R5", "R5b", "R0")


def matched_budget(rec: pd.DataFrame) -> pd.DataFrame:
    """Each strategy against random retention given the SAME number of original words per image.
    Random retention at several rates (R3 1%, R4 5%, R5 20%, R5b 50%, with R1 = none and R0 = all) traces
    recovery as a function of original words per image; it is interpolated at each strategy's own budget.
    advantage > 0 = the strategy recovers more than simply keeping that much original text at random."""
    if not len(rec) or "alt_words_per_image" not in rec:
        return pd.DataFrame()
    cols = [c for c in rec.columns if c.startswith("rec.")]
    out = []
    for keys, g in rec.groupby(["loop", "gen", "encoder", "text_init", "seed"]):
        g = g.copy()
        g["alt_words_per_image"] = pd.to_numeric(g["alt_words_per_image"], errors="coerce")
        curve = g[g["strategy"].isin(RANDOM_CURVE)].dropna(subset=["alt_words_per_image"])
        if curve["strategy"].nunique() < 3:
            continue  # too few points to draw the random curve
        curve = curve.sort_values("alt_words_per_image")
        for _, r in g[~g["strategy"].isin(RANDOM_CURVE)].iterrows():
            x = r["alt_words_per_image"]
            if pd.isna(x):
                continue
            row = dict(zip(["loop", "gen", "encoder", "text_init", "seed"], keys),
                       strategy=r["strategy"], alt_words_per_image=float(x),
                       inside_curve=bool(curve["alt_words_per_image"].min() <= x <= curve["alt_words_per_image"].max()))
            for c in cols:
                pts = curve.dropna(subset=[c])
                if len(pts) < 2 or pd.isna(r[c]):
                    continue
                base = float(np.interp(x, pts["alt_words_per_image"], pts[c]))
                row[c] = float(r[c])
                row["random_" + c] = base
                row["adv_" + c] = float(r[c]) - base
            out.append(row)
    return pd.DataFrame(out)


def handcheck_anchors(cfg, store, n=300):
    from gke.data.gen0 import load_meta
    from gke.text import concepts as C
    anc = C.load(store, "anchors")
    vocab = C.load(store, "vocab")
    f0 = dict(zip(vocab["concept"], vocab["f0"]))
    meta = load_meta(store, "train")[["key", "url", "alt"]]
    rows = []
    for r in anc[anc["prefix"] != ""].merge(meta, on="key").itertuples(index=False):
        for a in r.anchors:
            c = ("e:" if " " in a or a[:1].isupper() else "n:") + a.lower()
            rows.append({"key": r.key, "url": r.url, "alt": r.alt, "anchor": a, "f0": f0.get(c, f0.get("n:" + a.lower(), 0))})
    df = pd.DataFrame(rows)
    if not len(df):
        log("[c-handcheck] no anchors")
        return
    df["bin"] = np.floor(np.log2(df["f0"].clip(lower=1))).astype(int)
    per = max(1, n // df["bin"].nunique())
    s = df.groupby("bin", group_keys=False).apply(lambda g: g.sample(min(per, len(g)), random_state=0))
    s["anchor_matches_image (y/n)"] = ""
    s.to_csv(store.path("handcheck/anchors.csv"), index=False)
    store.push("handcheck/anchors.csv")
    log(f"[c-handcheck] {len(s)} anchors across {df['bin'].nunique()} frequency bins -> handcheck/anchors.csv")
