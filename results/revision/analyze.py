"""Revision analysis (reviewer items B1-B4) from the r-revision run. CPU, about a minute.

    python results/revision/analyze.py            # names = the 53 hand-checked real names (primary)
    python results/revision/analyze.py --all-names  # names = all 75 the detector found (robustness)

Reads data/ (the run's revision_results.zip, unpacked) and writes tables/ (CSV + Markdown).
Concept-level uncertainty: per-concept AUCs are averaged over seeds, then concepts are resampled (paired between
the models compared) 2,000 times; intervals are 2.5-97.5 percentiles.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import sys

HERE = Path(__file__).resolve().parent
ALL_NAMES = "--all-names" in sys.argv
DATA, TAB = HERE / "data", HERE / ("tables_all_names" if ALL_NAMES else "tables")
_chk = pd.read_csv(DATA / "names_checked.csv")
NAME_FILTER = None if ALL_NAMES else {"e:" + c for c in _chk.loc[_chk["is_real_name (y/n)"] == "y", "concept"]}
TAB.mkdir(exist_ok=True)
RNG = np.random.default_rng(0)
NB = 2000
EQ_MARGIN = 0.01  # equivalence margin for TAS vs random, in AUC (about a fifth of the Florence-2 name gap)

runs = pd.read_csv(DATA / "sty_runs.csv")
runs["setup"] = runs["x.encoder"] + "-" + runs["x.text_init"]
runs["cap"] = runs["x.loop"].map({"florence_main": "F", "llava": "L", "gen0": "-"})
SETUPS = {"clip-bert": "CLIP + BERT", "clip-pretrained": "CLIP + pretrained text", "siglip-bert": "SigLIP + BERT"}
CAPS = {"F": "Florence-2", "L": "LLaMA-3"}


def md(df):
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def save(df, name, note):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(md(df) + "\n\n" + note + "\n", encoding="utf-8")
    print(f"\n== {name}\n" + md(df))


def pc_table(rid):
    """Per-concept AUC for one run, with the dedup column (from the run itself or from the re-evaluation)."""
    base = pd.read_parquet(DATA / "per_concept" / f"{rid}__per_concept.parquet")
    dd = DATA / "per_concept" / f"{rid}__per_concept_dedup.parquet"
    if "auc_dedup" not in base and dd.exists():
        d = pd.read_parquet(dd).set_index("concept")
        assert np.allclose(d.loc[base["concept"], "auc"].to_numpy(), base["auc"].to_numpy(), atol=1e-4), rid
        base["auc_dedup"] = d.loc[base["concept"], "auc_dedup"].to_numpy()
    return base.set_index("concept")


def model_ids(setup, cap, strategy):
    loop = "gen0" if strategy == "R0" else {"F": "florence_main", "L": "llava"}[cap]
    r = runs[(runs.setup == setup) & (runs["x.loop"] == loop) & (runs["x.strategy"] == strategy)]
    return r["run_id"].tolist()


_cache = {}


def concept_auc(setup, cap, strategy, col="auc"):
    """Seed-averaged per-concept AUC (Series indexed by concept) and the group of each concept."""
    key = (setup, "-" if strategy == "R0" else cap, strategy, col)
    if key not in _cache:
        ids = model_ids(setup, cap, strategy)
        if not ids:
            _cache[key] = None
        else:
            tabs = [pc_table(r) for r in ids]
            _cache[key] = (pd.concat([t[col] for t in tabs], axis=1).mean(1), tabs[0]["group"], len(ids))
    return _cache[key]


def boot_mean(vals_by_model, fn):
    """vals_by_model: list of aligned arrays (same concepts). fn(list of means) -> statistic. Paired resample."""
    n = len(vals_by_model[0])
    est = fn([v.mean() for v in vals_by_model])
    idx = RNG.integers(0, n, (NB, n))
    bs = np.array([fn([v[i].mean() for v in vals_by_model]) for i in idx])
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), bs


def group_vals(models, group, col="auc"):
    """Aligned per-concept arrays of one concept group for several (setup, cap, strategy) models."""
    got = [concept_auc(*m, col=col) for m in models]
    if any(g is None for g in got):
        return None
    grp = got[0][1]
    cons = grp[grp == group].index
    if group == "ent" and NAME_FILTER is not None:
        cons = [c for c in cons if c in NAME_FILTER]
    if col == "auc_dedup":
        cons = [c for c in cons if all(np.isfinite(g[0].get(c, np.nan)) for g in got)]
    return [g[0].loc[cons].to_numpy() for g in got]


def ci(est, lo, hi, pct=False):
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: f"{v:+.3f}")
    return f"{f(est)} [{f(lo)}, {f(hi)}]"


# ---------------------------------------------------------------- table R1: the gap in every setup (B2, B3)
rows = []
for setup, slab in SETUPS.items():
    for cap, clab in CAPS.items():
        if concept_auc(setup, cap, "R1") is None:
            continue
        for group, glab in (("ent", "Names"), ("noun", "Common nouns")):
            v = group_vals([(setup, cap, "R0"), (setup, cap, "R1")], group)
            r0, r1 = v[0].mean(), v[1].mean()
            gap = boot_mean(v, lambda m: m[1] - m[0])
            share = boot_mean(v, lambda m: (m[0] - m[1]) / (m[0] - 0.5))
            row = [slab, clab, glab, concept_auc(setup, cap, "R1")[2], round(r0, 3), round(r1, 3), ci(*gap[:3]),
                   ci(*share[:3], pct=True)]
            for fix in ("R4", "R13"):
                w = group_vals([(setup, cap, "R0"), (setup, cap, "R1"), (setup, cap, fix)], group)
                if w is None:
                    row.append("not run")
                    continue
                rec = boot_mean(w, lambda m: (m[2] - m[1]) / (m[0] - m[1]) if abs(m[0] - m[1]) > 0.01 else np.nan)
                row.append(f"{w[2].mean():.3f}; rec. " + (ci(*rec[:3], pct=True) if np.isfinite(rec[0]) else "n/a (no gap)"))
            rows.append(row)
t1 = pd.DataFrame(rows, columns=["Setup", "Captioner", "Concepts", "Seeds", "R0 AUC", "R1 AUC", "R1 − R0 [95% CI]",
                                 "Above-chance ability lost", "R4 (5% alt): AUC; recovery", "R13 (fusion): AUC; recovery"])
save(t1, "tableR1_style_free_gap_by_setup",
     "Style-free name-only queries, per-concept AUC averaged over seeds; 95% CIs from 2,000 paired bootstrap "
     "resamples of concepts (75 names, 730 common nouns). Above-chance ability lost = (R0 − R1) / (R0 − 0.5). "
     "Recovery = (fix − R1) / (R0 − R1), shown only where the gap exceeds 0.01 AUC.")

# ---------------------------------------------------------------- table R2: style-free matched budget (B1, B3)
words = runs.groupby(["setup", "cap", "x.strategy"])["x.alt_words_per_image"].mean()


def budget(setup, cap, s):
    return 10.76 if s == "R0" else float(words.get((setup, cap, s), np.nan))


CURVE = ["R1", "R3", "R4", "R5", "R5b", "R0"]


def advantage(setup, cap, s, group, col="auc", log=False):
    pts = [p for p in CURVE if concept_auc(setup, cap, p) is not None]
    models = [(setup, cap, p) for p in pts] + [(setup, cap, s)]
    v = group_vals(models, group, col)
    xs = np.array([budget(setup, cap, p) for p in pts])
    xq = budget(setup, cap, s)
    tf = (lambda x: np.log1p(x)) if log else (lambda x: x)

    def fn(m):
        r0, r1 = m[pts.index("R0")], m[pts.index("R1")]
        rec = [(mm - r1) / (r0 - r1) for mm in m]
        return rec[-1] - np.interp(tf(xq), tf(xs), rec[:-1])
    return boot_mean(v, fn)


rows = []
for setup, cap in (("clip-bert", "F"), ("clip-bert", "L")):
    for s in ["R3", "R4", "R5", "R5b", "R8", "R10", "R11", "R12", "R13", "R2"]:
        if concept_auc(setup, cap, s) is None:
            continue
        row = [CAPS[cap], s, round(budget(setup, cap, s), 2)]
        for group in ("ent", "noun"):
            v = group_vals([(setup, cap, "R0"), (setup, cap, "R1"), (setup, cap, s)], group)
            row.append(round(v[2].mean(), 3))
            if s in CURVE:
                row += ["(curve)", "(curve)"]
            elif abs(v[0].mean() - v[1].mean()) < 0.01:
                row += ["n/a (no gap)", "n/a (no gap)"]
            else:
                a = advantage(setup, cap, s, group)
                b = advantage(setup, cap, s, group, log=True)
                row += [ci(*a[:3], pct=True), ci(*b[:3], pct=True)]
        rows.append(row)
t2 = pd.DataFrame(rows, columns=["Captioner", "Strategy", "Orig. words / image", "Names AUC",
                                 "Names adv. (linear)", "Names adv. (log)", "Common AUC",
                                 "Common adv. (linear)", "Common adv. (log)"])
save(t2, "tableR2_style_free_matched_budget",
     "CLIP + BERT, style-free name-only queries. Advantage = recovery minus the random-retention curve's recovery "
     "at the same original-word budget, in points of the R1–R0 gap, with the curve interpolated linearly in words "
     "or in log(1 + words). 95% CIs from paired concept bootstrap. For Florence-2 common nouns R1 already equals "
     "R0, so recovery there is undefined and the advantage is noise.")

# ---------------------------------------------------------------- table R3: TAS equivalence (B3)
rows = []
for other in ("R11", "R4", "R8", "R12"):
    for group, glab in (("ent", "Names"), ("noun", "Common nouns")):
        v = group_vals([("clip-bert", "F", "R10"), ("clip-bert", "F", other)], group)
        est, lo, hi, bs = boot_mean(v, lambda m: m[0] - m[1])
        lo90, hi90 = np.percentile(bs, 5), np.percentile(bs, 95)
        eq = "equivalent" if (lo90 > -EQ_MARGIN and hi90 < EQ_MARGIN) else (
            "different" if (lo > 0 or hi < 0) else "inconclusive")
        rows.append([f"TAS vs {other}", glab, f"{est:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]", f"[{lo90:+.4f}, {hi90:+.4f}]", eq])
t3 = pd.DataFrame(rows, columns=["Comparison", "Concepts", "AUC difference", "95% CI", "90% CI (TOST)",
                                 f"Verdict (margin ±{EQ_MARGIN})"])
save(t3, "tableR3_tas_equivalence",
     "Florence-2, CLIP + BERT, 3 seeds each, style-free queries. Paired concept bootstrap. Equivalent = the 90% CI "
     f"lies inside ±{EQ_MARGIN} AUC (two one-sided tests at 5%); different = the 95% CI excludes 0.")

# ---------------------------------------------------------------- table R4: alt-query matched budget, linear vs log (B3)
alt = runs.groupby(["setup", "cap", "x.strategy"])["m.alt.all.R@5"].agg(["mean", "min", "max"])
rows = []
for cap in ("F", "L"):
    pts = [p for p in CURVE if (("clip-bert", "-" if p == "R0" else cap, p) in alt.index)]
    xs = np.array([budget("clip-bert", cap, p) for p in pts])
    ys = np.array([alt.loc[("clip-bert", "-" if p == "R0" else cap, p), "mean"] for p in pts])
    r0, r1 = ys[pts.index("R0")], ys[pts.index("R1")]
    rec = (ys - r1) / (r0 - r1)
    for s in ["R8", "R10", "R11", "R12", "R13", "R2"]:
        if ("clip-bert", cap, s) not in alt.index:
            continue
        x, y = budget("clip-bert", cap, s), alt.loc[("clip-bert", cap, s), "mean"]
        r = (y - r1) / (r0 - r1)
        rows.append([CAPS[cap], s, round(x, 2), round(y, 3), f"{100 * r:.0f}%",
                     f"{100 * (r - np.interp(x, xs, rec)):+.1f}", f"{100 * (r - np.interp(np.log1p(x), np.log1p(xs), rec)):+.1f}"])
t4 = pd.DataFrame(rows, columns=["Captioner", "Strategy", "Orig. words / image", "Alt-query R@5", "Recovery",
                                 "Adv. linear (pts)", "Adv. log (pts)"])
save(t4, "tableR4_alt_query_interpolation",
     f"CLIP + BERT, alt-text queries, style-check runs (3 seeds). Random curve points: "
     f"{', '.join(CURVE)} where run. Linear = interpolation in words, log = in log(1 + words).")

# ---------------------------------------------------------------- table R5: retrieval by query style, every strategy
cols = {"alt": "m.alt.all.R@5", "florence": "m.florence.all.R@5", "llava": "m.llava.all.R@5"}
g = runs.groupby(["setup", "cap", "x.strategy"])
rows = []
for (setup, cap, s), r in g:
    rows.append([SETUPS[setup], {"F": "Florence-2", "L": "LLaMA-3", "-": "alt-text"}[cap], s, len(r),
                 *[round(r[c].mean(), 3) for c in cols.values()],
                 round(r["m.zeroshot.flickr.t2i_R@5"].mean(), 3), round(r["m.zeroshot.letitwag.top1"].mean(), 3)])
t5 = pd.DataFrame(rows, columns=["Setup", "Captions", "Strategy", "Seeds", "Alt-text R@5", "Florence-style R@5",
                                 "LLaMA-style R@5", "Flickr R@5", "Let-It-Wag top-1"])
save(t5, "tableR5_query_style_all_runs", "Means over seeds of every style-check run.")

# ---------------------------------------------------------------- table R6: near duplicates (B4)
rows = []
for setup in SETUPS:
    for cap in CAPS:
        if concept_auc(setup, cap, "R1") is None:
            continue
        for group, glab in (("ent", "Names"), ("noun", "Common nouns")):
            a = group_vals([(setup, cap, "R0"), (setup, cap, "R1")], group, "auc")
            b = group_vals([(setup, cap, "R0"), (setup, cap, "R1")], group, "auc_dedup")
            rows.append([SETUPS[setup], CAPS[cap], glab, f"{a[1].mean() - a[0].mean():+.3f}",
                         f"{b[1].mean() - b[0].mean():+.3f}", len(b[0])])
t6 = pd.DataFrame(rows, columns=["Setup", "Captioner", "Concepts", "R1 − R0, all test images",
                                 "R1 − R0, near duplicates removed", "Concepts left"])
nd = pd.read_parquet(DATA / "near_dups.parquet")
save(t6, "tableR6_near_duplicates",
     f"Test images with a training image at CLIP image-embedding cosine ≥ 0.95: {(nd.max_cos >= 0.95).sum()} of "
     f"{len(nd)} ({(nd.max_cos >= 0.98).sum()} at ≥ 0.98).")

# ---------------------------------------------------------------- table R7: hand-checked names only (B4)
chk = pd.read_csv(DATA / "names_checked.csv")
REAL = {"e:" + c for c in chk.loc[chk["is_real_name (y/n)"] == "y", "concept"]}
VISUAL = {"e:" + c for c in chk.loc[(chk["is_real_name (y/n)"] == "y") & ~chk["type (place/org/brand/product/work/event/other)"]
                                    .str.contains("source", na=False), "concept"]}
rows = []
for setup in SETUPS:
    for cap in CAPS:
        if concept_auc(setup, cap, "R1") is None:
            continue
        for lab, keep in (("all 75 detected", None), (f"real names ({len(REAL)})", REAL),
                          (f"real, not image sources ({len(VISUAL)})", VISUAL)):
            models = [(setup, cap, "R0"), (setup, cap, "R1")]
            got = [concept_auc(*m) for m in models]
            grp = got[0][1]
            cons = [c for c in grp[grp == "ent"].index if keep is None or c in keep]
            v = [g[0].loc[cons].to_numpy() for g in got]
            gap = boot_mean(v, lambda m: m[1] - m[0])
            rows.append([SETUPS[setup], CAPS[cap], lab, round(v[0].mean(), 3), round(v[1].mean(), 3), ci(*gap[:3])])
t7 = pd.DataFrame(rows, columns=["Setup", "Captioner", "Names used", "R0 AUC", "R1 AUC", "R1 − R0 [95% CI]"])
save(t7, "tableR7_checked_names",
     "Name-only AUC gap on the detector's 75 names, on the 53 judged real names in the hand check "
     "(data/names_checked.csv), and on those minus 3 names that only label the image's source "
     "(Pinterest, Shutterstock, Reuters).")

# ---------------------------------------------------------------- table R8: untuned CLIP text encoder baseline
import json as _json
_u = pd.read_parquet(DATA / "untuned_clip_per_concept.parquet").set_index("concept")
_um = _json.loads((DATA / "untuned_clip_metrics.json").read_text())
rows = []
for cap in CAPS:
    for s in ("R0", "R1", "R4", "R13"):
        a = concept_auc("clip-pretrained", cap, s)
        row = [CAPS[cap] if s != "R0" else "alt-text", s]
        for group in ("ent", "noun"):
            g = a[1]
            cons = [c for c in g[g == group].index if group != "ent" or NAME_FILTER is None or c in NAME_FILTER]
            est = boot_mean([a[0].loc[cons].to_numpy(), _u.loc[cons, "auc"].to_numpy()], lambda m: m[0] - m[1])
            row += [round(a[0].loc[cons].mean(), 3), ci(*est[:3])]
        lw = runs[(runs.setup == "clip-pretrained") & (runs["x.strategy"] == s) &
                  (runs["x.loop"] == ("gen0" if s == "R0" else {"F": "florence_main", "L": "llava"}[cap]))]
        row.append(round(lw["m.zeroshot.letitwag.top1"].mean(), 3))
        rows.append(row)
_g = _u["group"]
_names = [c for c in _g[_g == "ent"].index if NAME_FILTER is None or c in NAME_FILTER]
rows.append(["(none)", "untuned", round(_u.loc[_names, "auc"].mean(), 3), "–",
             round(_u.loc[_g == "noun", "auc"].mean(), 3), "–", _um["zeroshot"]["letitwag"]["top1"]])
t8 = pd.DataFrame(rows, columns=["Captions", "Model", "Names AUC", "Names vs untuned [95% CI]", "Common AUC",
                                 "Common vs untuned [95% CI]", "Let-It-Wag top-1"])
save(t8, "tableR8_untuned_baseline",
     "CLIP + pretrained text encoder, style-free queries. Each fine-tuned model compared with CLIP's text encoder "
     "before any fine-tuning (paired concept bootstrap).")
