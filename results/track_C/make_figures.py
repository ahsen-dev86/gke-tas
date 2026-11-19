"""Track C (Experiment 3) figures and tables for the write-up.

    python results/track_C/make_figures.py

Reads results/track_C/data/ (the c-stats CSVs from the store plus numbers parsed from the C2/C3 logs) and writes
figures (PNG + PDF, sized for an IEEE two-column paper) to figures/ and tables (CSV + Markdown) to tables/.
The style-neutral "template" queries are left out: every strategy, including the original alt-text, scored ~3-4%
R@5 on them, so they do not measure anything.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, FIG, TAB = HERE / "data", HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

NAMES = {
    "R0": "Original alt-text", "R1": "AI captions only", "R2": "50/50 mix", "R3": "Random 1%",
    "R4": "Random 5%", "R5": "Random 20%", "R5b": "Random 50%", "R8": "Anchoring only",
    "R10": "TAS (targeted + anchoring)", "R11": "Random + anchoring", "R12": "Names appended",
    "R13": "LLM fusion",
}
RANDOM = ["R1", "R3", "R4", "R5", "R5b", "R0"]          # the random-retention curve, in budget order
OTHERS = ["R8", "R12", "R11", "R10", "R13", "R2"]
ORDER = ["R1", "R3", "R8", "R12", "R4", "R11", "R10", "R5", "R13", "R5b", "R2", "R0"]
COLOR = {"random": "#7f7f7f", "R10": "#d95f02", "R11": "#1b9e77", "R8": "#7570b3", "R12": "#a6761d",
         "R13": "#e7298a", "R2": "#66a61e", "R0": "#222222", "R1": "#222222"}
METRICS = {  # column stem in recovery.csv -> label
    "alt.all.R@5": "All queries", "alt.entity.R@5": "Name queries", "alt.common.R@5": "Common concepts",
    "alt.rare.R@5": "Rare concepts", "zeroshot.flickr.t2i_R@5": "Flickr text-to-image",
    "zeroshot.coco.t2i_R@5": "COCO text-to-image",
}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote figures/" + name)


def color(s):
    return COLOR.get(s, COLOR["random"])


def md(df, index=True, floatfmt=".4f"):
    """A Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def write(path, text):
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- load
rec = pd.read_csv(DATA / "recovery.csv")
mb = pd.read_csv(DATA / "matched_budget.csv")
cmp_ = pd.read_csv(DATA / "comparisons.csv")
runs = pd.read_csv(DATA / "runs_from_log.csv")
caps = pd.read_csv(DATA / "caption_metrics.csv")


def r0_rows():
    """recovery.csv has no rows for R0 (it is the reference). Its R@5 for the two alt-text metrics is in the log;
    for the others, invert rec = (s - R1) / (R0 - R1) using the strategies with the largest recovery."""
    out = []
    for seed, g in rec.groupby("seed"):
        r1 = g[g.strategy == "R1"].iloc[0]
        row = {"seed": seed, "strategy": "R0"}
        lg = runs[(runs.strategy == "R0") & (runs.seed == seed)].iloc[0]
        row["alt_words_per_image"] = lg.alt_words_per_image
        for stem in METRICS:
            r = g[(g.strategy != "R1") & (g[f"rec.{stem}"].abs() > 0.15)]
            gaps = (r[f"m.{stem}"] - r1[f"m.{stem}"]) / r[f"rec.{stem}"]
            row[f"m.{stem}"] = r1[f"m.{stem}"] + gaps.median()
        row["m.alt.all.R@5"], row["m.alt.entity.R@5"] = lg.alt_all_R5, lg.alt_entity_R5  # measured, not derived
        out.append(row)
    return pd.DataFrame(out)


full = pd.concat([rec, r0_rows()], ignore_index=True)
cols = ["alt_words_per_image"] + [f"m.{s}" for s in METRICS]
mean = full.groupby("strategy")[cols].mean()
sd = full.groupby("strategy")[cols].std(ddof=1)
r0, r1 = mean.loc["R0"], mean.loc["R1"]

# ---------------------------------------------------------------- tables
t = pd.DataFrame(index=ORDER)
t["Strategy"] = [NAMES[s] for s in ORDER]
t["Original words / image"] = mean.loc[ORDER, "alt_words_per_image"].round(2)
for stem, lab in METRICS.items():
    t[f"{lab} R@5"] = [f"{mean.loc[s, f'm.{stem}']:.3f} ± {sd.loc[s, f'm.{stem}']:.3f}" for s in ORDER]
t["Recovery (all)"] = ((mean.loc[ORDER, "m.alt.all.R@5"] - r1["m.alt.all.R@5"])
                       / (r0["m.alt.all.R@5"] - r1["m.alt.all.R@5"])).round(2)
t["Recovery (names)"] = ((mean.loc[ORDER, "m.alt.entity.R@5"] - r1["m.alt.entity.R@5"])
                         / (r0["m.alt.entity.R@5"] - r1["m.alt.entity.R@5"])).round(2)
t.index.name = "id"
t.to_csv(TAB / "table1_strategies.csv")
write(TAB / "table1_strategies.md", md(t) + "\n\nMean ± SD over 3 seeds (CLIP image tower, BERT "
                                          "text tower, 100k training pairs). Recovery = (s − R1) / (R0 − R1). R0's "
                                          "rare/common/zero-shot values are derived from recovery.csv.\n")
print("wrote tables/table1_strategies")

adv_cols = {"alt.all": "All queries", "alt.entity": "Name queries", "alt.common": "Common concepts",
            "alt.rare": "Rare concepts", "zeroshot.flickr.t2i": "Flickr t2i", "zeroshot.coco.t2i": "COCO t2i"}


def adv_col(k):
    return f"adv_rec.{k}_R@5" if k.startswith("zeroshot") else f"adv_rec.{k}.R@5"


mb_order = [s for s in ["R8", "R12", "R11", "R10", "R13", "R2"] if s in set(mb.strategy)]
ta = pd.DataFrame(index=mb_order)
ta["Strategy"] = [NAMES[s] for s in mb_order]
ta["Original words / image"] = mb.groupby("strategy")["alt_words_per_image"].mean().loc[mb_order].round(2)
for k, lab in adv_cols.items():
    g = mb.groupby("strategy")[adv_col(k)]
    ta[lab] = [f"{100 * g.mean()[s]:+.1f} [{100 * g.min()[s]:+.1f}, {100 * g.max()[s]:+.1f}]" for s in mb_order]
ta.index.name = "id"
ta.to_csv(TAB / "table2_matched_budget.csv")
write(TAB / "table2_matched_budget.md", 
    md(ta) + "\n\nAdvantage over random retention at the same number of original words per image, in "
    "percentage points of the R1→R0 gap: mean over 3 seeds [min, max]. Above 0 = better than keeping that much "
    "original text at random. R2 lies outside the random curve's range for some metrics (inside_curve = False). "
    "Flickr/COCO columns: there R0 scores BELOW R1, so a positive value means a LARGER drop on the zero-shot "
    "benchmark than random retention at that budget, i.e. worse.\n")
print("wrote tables/table2_matched_budget")

tc = cmp_.copy()
tc["comparison"] = tc.a.map(NAMES) + " vs " + tc.b.map(NAMES)
tc = tc[["comparison", "seed", "diff", "lo", "hi", "p", "p_holm", "significant"]]
tc["seed"] = tc["seed"].astype(int)
tc.to_csv(TAB / "table3_paired_comparisons.csv", index=False)
write(TAB / "table3_paired_comparisons.md", 
    md(tc, index=False) + "\n\nPaired bootstrap over 312 concepts (difference in per-concept "
    "R@5); p_holm = Holm-corrected within each seed. Only TAS vs names-appended (seed 2) survives correction.\n")
print("wrote tables/table3_paired_comparisons")

write(TAB / "table4_caption_metrics.md", md(caps, index=False, floatfmt=".3f") + "\n")
caps.to_csv(TAB / "table4_caption_metrics.csv", index=False)
print("wrote tables/table4_caption_metrics")

# ---------------------------------------------------------------- figure 1: what the captions keep
fig, ax = plt.subplots(figsize=(3.4, 2.2))
c = caps.set_index("caption_set")
sets = ["gen1_plain (train)", "gen1_anchored (train)"]
lab = ["AI captions (plain)", "AI captions (anchored)"]
x = np.arange(2)
ax.bar(x - 0.18, [c.loc[s, "entity_retention"] * 100 for s in sets], 0.36, label="Names kept", color="#d95f02")
ax.bar(x + 0.18, [c.loc[s, "rare_noun_retention"] * 100 for s in sets], 0.36, label="Rare nouns kept",
       color="#7570b3")
for i, s in enumerate(sets):
    ax.text(i - 0.18, c.loc[s, "entity_retention"] * 100 + 2, f"{c.loc[s, 'entity_retention'] * 100:.0f}%",
            ha="center", fontsize=7)
    ax.text(i + 0.18, c.loc[s, "rare_noun_retention"] * 100 + 2, f"{c.loc[s, 'rare_noun_retention'] * 100:.0f}%",
            ha="center", fontsize=7)
ax.set_xticks(x, lab)
ax.set_ylabel("% of the alt-text's concepts\nstill in the caption")
ax.set_ylim(0, 112)
ax.legend(frameon=False, loc="upper left")
ax.set_title("Recaptioning drops names and rare nouns; anchoring keeps them")
save(fig, "fig1_caption_retention")

# ---------------------------------------------------------------- figure 2: retrieval by strategy
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
for ax, stem, title in zip(axes, ["alt.all.R@5", "alt.entity.R@5"], ["All alt-text queries", "Name queries"]):
    m = mean.loc[ORDER, f"m.{stem}"]
    e = sd.loc[ORDER, f"m.{stem}"]
    ax.bar(range(len(ORDER)), m, yerr=e, capsize=1.5, color=[color(s) for s in ORDER], width=0.75)
    ax.axhline(r0[f"m.{stem}"], ls="--", lw=0.8, color="#222222")
    ax.axhline(r1[f"m.{stem}"], ls=":", lw=0.8, color="#222222")
    ax.set_xticks(range(len(ORDER)), [NAMES[s] for s in ORDER], rotation=55, ha="right")
    lo = r1[f"m.{stem}"] - 0.03
    ax.set_ylim(lo, r0[f"m.{stem}"] + 0.02)
    ax.set_ylabel("Text-to-image R@5")
    ax.set_title(title)
fig.suptitle("Retrieval of the original alt-text after training on each caption set (mean ± SD, 3 seeds)",
             fontsize=8.5, y=1.02)
save(fig, "fig2_retrieval_by_strategy")

# ---------------------------------------------------------------- figure 3: recovery vs budget
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ax, stem, title in zip(axes, ["alt.all.R@5", "alt.entity.R@5"], ["All alt-text queries", "Name queries"]):
    def recov(s):
        v = full[full.strategy == s][f"m.{stem}"]
        return (v - r1[f"m.{stem}"]) / (r0[f"m.{stem}"] - r1[f"m.{stem}"])
    xs = [mean.loc[s, "alt_words_per_image"] for s in RANDOM]
    ys = [recov(s).mean() * 100 for s in RANDOM]
    ax.plot(xs, ys, "-o", color=COLOR["random"], ms=3.5, lw=1.2, label="Random retention (1–50%)", zorder=2)
    for s in OTHERS:
        v = recov(s) * 100
        ax.errorbar(mean.loc[s, "alt_words_per_image"], v.mean(), yerr=v.std(ddof=1), fmt="o",
                    color=color(s), ms=4.5, capsize=2, label=NAMES[s], zorder=3)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xticks([0, 0.1, 0.3, 1, 3, 10], ["0", "0.1", "0.3", "1", "3", "10"])
    ax.set_xlabel("Original alt-text words per training image")
    ax.set_ylabel("Recovery of the AI-caption loss (%)")
    ax.axhline(0, lw=0.6, color="#999999")
    ax.axhline(100, lw=0.6, color="#999999", ls="--")
    ax.set_title(title)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("How much of the loss each strategy recovers, against how much original text it keeps", fontsize=8.5,
             y=1.02)
save(fig, "fig3_recovery_vs_budget")

# ---------------------------------------------------------------- figure 4: matched-budget advantage
fig, ax = plt.subplots(figsize=(3.5, 2.5))
order = ["R8", "R12", "R11", "R10", "R13"]
w = 0.38
for j, (k, lab_, hatch) in enumerate([("alt.all", "All queries", None), ("alt.entity", "Name queries", "///")]):
    g = mb[mb.strategy.isin(order)].groupby("strategy")[adv_col(k)]
    vals = g.mean().loc[order] * 100
    xs = np.arange(len(order)) + (j - 0.5) * w
    ax.bar(xs, vals, w, color=[color(s) for s in order], hatch=hatch, edgecolor="white", lw=0, label=lab_)
    for i, s in enumerate(order):
        pts = mb[mb.strategy == s][adv_col(k)] * 100
        ax.scatter([xs[i]] * len(pts), pts, s=5, color="black", zorder=3)
ax.axhline(0, color="black", lw=0.7)
ax.set_xticks(range(len(order)), [NAMES[s] for s in order], rotation=30, ha="right")
ax.set_ylabel("Advantage over random retention\nat the same budget (% of gap)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="#999999", label="All queries"),
                   Patch(facecolor="#999999", hatch="///", edgecolor="white", label="Name queries")],
          frameon=False, fontsize=6.5, loc="lower left")
ax.set_title("No strategy beats random retention by much;\nLLM fusion falls well below it")
save(fig, "fig4_matched_budget_advantage")

# ---------------------------------------------------------------- figure 5: the trade-off
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ax, stem, title in zip(axes, ["zeroshot.flickr.t2i_R@5", "zeroshot.coco.t2i_R@5"],
                           ["Flickr30k text-to-image", "COCO text-to-image"]):
    xr = [mean.loc[s, f"m.{stem}"] for s in RANDOM]
    yr = [mean.loc[s, "m.alt.entity.R@5"] for s in RANDOM]
    ax.plot(xr, yr, "-o", color=COLOR["random"], ms=3.5, lw=1.2, label="Random retention", zorder=2)
    for s in RANDOM:
        if s in ("R0", "R1"):
            ax.annotate(NAMES[s], (mean.loc[s, f"m.{stem}"], mean.loc[s, "m.alt.entity.R@5"]), fontsize=6.5,
                        xytext=(5, -3) if s == "R0" else (-5, 1), ha="left" if s == "R0" else "right",
                        textcoords="offset points")
    for s in OTHERS:
        ax.scatter(mean.loc[s, f"m.{stem}"], mean.loc[s, "m.alt.entity.R@5"], color=color(s), s=22, zorder=3,
                   label=NAMES[s])
    ax.set_xlabel(f"{title} R@5 (zero-shot)")
    ax.set_ylabel("Name-query R@5 (alt-text)")
    ax.set_title(title)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.5, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(wspace=0.3)
fig.suptitle("Keeping original text trades generic benchmark accuracy for names; LLM fusion loses on both",
             fontsize=8.5, y=1.02)
save(fig, "fig5_tradeoff_names_vs_benchmarks")

# ---------------------------------------------------------------- figure 6: concept groups
fig, ax = plt.subplots(figsize=(7.0, 2.4))
groups = ["alt.all.R@5", "alt.entity.R@5", "alt.common.R@5", "alt.rare.R@5"]
show = ["R1", "R4", "R11", "R10", "R5", "R13", "R0"]
w = 0.12
for i, s in enumerate(show):
    xs = np.arange(len(groups)) + (i - (len(show) - 1) / 2) * w
    ax.bar(xs, [mean.loc[s, f"m.{g}"] for g in groups], w, yerr=[sd.loc[s, f"m.{g}"] for g in groups],
           capsize=1, color=color(s) if s not in ("R0", "R1", "R4", "R5") else
           {"R0": "#222222", "R1": "#cccccc", "R4": "#a0a0a0", "R5": "#6f6f6f"}[s], label=NAMES[s])
ax.set_xticks(range(len(groups)), [METRICS[g] for g in groups])
ax.set_ylabel("Text-to-image R@5")
ax.set_ylim(0.28, 0.54)
ax.legend(frameon=False, ncol=7, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
save(fig, "fig6_retrieval_by_concept_group")

print("\nKey numbers:")
for s in ["R1", "R10", "R11", "R13", "R0"]:
    print(f"  {NAMES[s]:28s} all {mean.loc[s, 'm.alt.all.R@5']:.3f}  names {mean.loc[s, 'm.alt.entity.R@5']:.3f}  "
          f"flickr {mean.loc[s, 'm.zeroshot.flickr.t2i_R@5']:.3f}  coco {mean.loc[s, 'm.zeroshot.coco.t2i_R@5']:.3f}")
