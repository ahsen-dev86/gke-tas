"""Track B (Experiment 2) figures and tables for the write-up.

    python results/track_B/make_figures.py

Experiment 2: what a REAL recaptioner (the LLaMA-3 captions shipped with Recap-DataComp-1B) costs a model trained on
its captions. 100,000 training pairs, 10,000 held-out images, three seeds. Three setups: CLIP image tower with a BERT
text tower (primary), CLIP with its own pretrained text tower, and SigLIP image tower with BERT (encoder check).

Reads results/track_B/data/ (the store's results/all_results.csv and analysis/recovery.csv, analysis/matched_budget.csv,
copied unchanged) and writes figures (PNG + PDF, sized for an IEEE two-column page) to figures/ and tables to tables/.

Everything is computed from all_results.csv, which has every run INCLUDING R0. recovery.csv and matched_budget.csv are
used only as a cross-check (the script stops if they disagree). One deliberate difference from the store's
matched_budget.csv: its random-retention curve has no R0 end point for this experiment (c-stats builds the curve from
recovery.csv, which has no R0 rows), so a strategy that keeps more original text than R5 (R2, 5.4 words/image) is
compared with a flat extrapolation of R5. Here R0 is added as the curve's end point (recovery = 1).
The style-neutral "template" queries are left out, as in Track C.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
DATA, FIG, TAB = HERE / "data", HERE / "figures", HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

SETUPS = [("clip", "bert", "CLIP + BERT"), ("clip", "pretrained", "CLIP + pretrained text"),
          ("siglip", "bert", "SigLIP + BERT")]
SETUP_COLOR = {"CLIP + BERT": "#4c72b0", "CLIP + pretrained text": "#dd8452", "SigLIP + BERT": "#55a868"}
NAMES = {"R0": "Original alt-text", "R1": "LLaMA-3 captions only", "R2": "50/50 mix", "R4": "Random 5%",
         "R5": "Random 20%", "R12": "Names appended", "R13": "LLM fusion"}
ORDER = ["R1", "R12", "R4", "R13", "R5", "R2", "R0"]      # by original words per image
CURVE = ["R1", "R4", "R5"]                                # random retention measured in this experiment (+ R0)
COLOR = {"random": "#7f7f7f", "R12": "#a6761d", "R13": "#e7298a", "R2": "#66a61e", "R0": "#222222", "R1": "#222222"}
METRICS = {"alt.all.R@5": "All queries", "alt.entity.R@5": "Name queries", "alt.rare.R@5": "Rare concepts",
           "alt.common.R@5": "Common concepts", "zeroshot.flickr.t2i_R@5": "Flickr text-to-image",
           "zeroshot.coco.t2i_R@5": "COCO text-to-image"}
SLICES = {"alt.all": "All", "alt.entity": "Names", "alt.rare": "Rare", "alt.number": "Numbers", "alt.common": "Common"}
ALT = ["alt.all.R@5", "alt.entity.R@5", "alt.rare.R@5", "alt.common.R@5"]   # recovery is defined on these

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


def md(df, index=True, floatfmt=".4g"):
    d = df.reset_index() if index else df
    fmt = lambda v: ("–" if v != v else format(v, floatfmt)) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def write(path, text):
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- load
raw = pd.read_csv(DATA / "all_results.csv")
raw = raw[(raw.kind == "train") & raw["x.loop"].isin(["llava", "gen0"])].copy()
raw = raw.rename(columns={"x.strategy": "strategy", "x.encoder": "encoder", "x.text_init": "text_init",
                          "x.seed": "seed", "x.alt_words_per_image": "words", "x.train_minutes": "minutes"})
raw["seed"] = raw["seed"].astype(int)
raw["setup"] = [dict(((e, t), n) for e, t, n in SETUPS).get((e, t)) for e, t in zip(raw.encoder, raw.text_init)]
raw = raw.dropna(subset=["setup"])
stems = list(METRICS) + ["alt.number.R@5"]
for s in stems:
    raw["v." + s] = raw["m." + s]
N = {k: int(raw[f"m.{k}.n"].iloc[0]) for k in SLICES if k != "alt.all"}
N["alt.all"] = int(raw["m.alt.all.n"].iloc[0])
print(f"{len(raw)} runs: " + ", ".join(f"{n}={int((raw.setup == n).sum())}" for _, _, n in SETUPS))
print("test slice sizes:", N)

R0 = {k: raw[(raw.setup == k) & (raw.strategy == "R0")].set_index("seed") for _, _, k in SETUPS}
by = lambda setup, s: raw[(raw.setup == setup) & (raw.strategy == s)].set_index("seed")


def mean_sd(setup, s, stem):
    v = by(setup, s)["v." + stem]
    return v.mean(), v.std(ddof=1)


def recovery(setup, s, stem):
    """per-seed recovery (s - R1) / (R0 - R1); R0 of the same seed, as c-stats does."""
    x, r1, r0 = by(setup, s)["v." + stem], by(setup, "R1")["v." + stem], R0[setup]["v." + stem]
    return (x - r1) / (r0 - r1)


# ---------------------------------------------------------------- cross-check against the store's own tables
rec = pd.read_csv(DATA / "recovery.csv")
rec = rec[rec["loop"] == "llava"]
worst = 0.0
for (enc, ti, s, seed), g in rec.groupby(["encoder", "text_init", "strategy", "seed"]):
    if s == "R1":
        continue
    name = dict(((e, t), n) for e, t, n in SETUPS)[(enc, ti)]
    for stem in ALT:
        mine = recovery(name, s, stem).loc[int(seed)]
        worst = max(worst, abs(mine - g["rec." + stem].iloc[0]))
assert worst < 1e-4, f"recovery.csv disagrees with all_results.csv (max difference {worst})"
print(f"cross-check: recovery.csv matches all_results.csv for every B run (max difference {worst:.1e})")


def matched(setup, s, stem):
    """per-seed advantage over random retention at the same words/image; curve R1(0) - R4 - R5 - R0(all words)."""
    out = []
    for seed in R0[setup].index:
        xs, ys = [0.0], [0.0]
        for c in CURVE[1:]:
            d = by(setup, c)
            xs.append(d.loc[seed, "words"])
            ys.append(recovery(setup, c, stem).loc[seed])
        xs.append(R0[setup].loc[seed, "words"])
        ys.append(1.0)
        w = by(setup, s).loc[seed, "words"]
        out.append(recovery(setup, s, stem).loc[seed] - float(np.interp(w, xs, ys)))
    return np.array(out)


mbo = pd.read_csv(DATA / "matched_budget.csv")
mbo = mbo[mbo["loop"] == "llava"]
for (ti, s), g in mbo.groupby(["text_init", "strategy"]):
    if s not in ("R12", "R13"):
        continue
    name = "CLIP + " + ("BERT" if ti == "bert" else "pretrained text")
    for stem in ALT:
        mine = matched(name, s, stem).mean()
        theirs = g["adv_rec." + stem].mean()
        assert abs(mine - theirs) < 1e-4, f"matched budget {name} {s} {stem}: {mine} vs {theirs}"
print("cross-check: my matched-budget advantage for R12 and R13 equals matched_budget.csv")

# ---------------------------------------------------------------- table 1: every strategy
rows = []
for enc, ti, name in SETUPS:
    for s in ORDER:
        if by(name, s).empty:
            continue
        r = {"Setup": name, "id": s, "Strategy": NAMES[s], "Original words / image": round(by(name, s)["words"].mean(), 2)}
        for stem, lab in METRICS.items():
            m, sd = mean_sd(name, s, stem)
            r[f"{lab} R@5"] = f"{m:.3f} ± {sd:.3f}"
        if s not in ("R0", "R1"):
            for stem, lab in (("alt.all.R@5", "all"), ("alt.entity.R@5", "names")):
                r[f"Recovery ({lab})"] = round(float(recovery(name, s, stem).mean()), 2)
        rows.append(r)
t1 = pd.DataFrame(rows)
t1.to_csv(TAB / "table1_strategies.csv", index=False)
write(TAB / "table1_strategies.md", md(t1, index=False) + "\n\nMean ± SD over 3 seeds (SD of the 3 training seeds only). "
      "100k training pairs, 10k held-out images; text-to-image R@5. Recovery = (s − R1) / (R0 − R1), per seed, then "
      "averaged. Flickr/COCO are zero-shot benchmarks. R0 for CLIP + BERT was trained in Track C's run (commit e19ed06), "
      "the other R0s here (commit 9ff13fb).\n")
print("wrote tables/table1_strategies")

# ---------------------------------------------------------------- table 2: does the loss reach the model, selectively?
rows = []
for enc, ti, name in SETUPS:
    r0, r1 = R0[name], by(name, "R1")
    r = {"Setup": name}
    for k, lab in SLICES.items():
        a, b = r0[f"m.{k}.R@5"], r1[f"m.{k}.R@5"]
        r[f"{lab}: R0"] = round(a.mean(), 3)
        r[f"{lab}: R1"] = round(b.mean(), 3)
        r[f"{lab}: loss (pts)"] = round(100 * (a - b).mean(), 1)
        r[f"{lab}: loss (% of R0)"] = round(100 * ((a - b) / a).mean(), 1)
    gap = 100 * ((r0["m.alt.entity.R@5"] - r1["m.alt.entity.R@5"]) - (r0["m.alt.common.R@5"] - r1["m.alt.common.R@5"]))
    r["Selective gap (pts)"] = f"{gap.mean():+.1f} [{gap.min():+.1f}, {gap.max():+.1f}]"
    # sampling error of the gap, from the number of test images in each slice; unpaired, so an upper bound
    var = 0.0
    for k in ("alt.entity", "alt.common"):
        p0, p1, n = r0[f"m.{k}.R@5"].mean(), r1[f"m.{k}.R@5"].mean(), N[k]
        var += (p0 * (1 - p0) + p1 * (1 - p1)) / n
    r["Test-set 95% half-width (pts, upper bound)"] = round(196 * np.sqrt(var), 1)
    rows.append(r)
t2 = pd.DataFrame(rows)
t2.to_csv(TAB / "table2_selective_loss.csv", index=False)
write(TAB / "table2_selective_loss.md", md(t2, index=False) + "\n\nR0 = original alt-text, R1 = LLaMA-3 captions only; "
      "text-to-image R@5, mean over 3 seeds. Loss = R0 − R1 in points of R@5 and as a share of R0. Selective gap = "
      "(loss on name queries) − (loss on common-concept queries), in points: mean [min, max] over seeds (R0 and R1 of the "
      "same seed). Above 0 = the loss is larger for names than for common objects. The last column is the sampling "
      f"error from the test set itself ({N['alt.entity']} name and {N['alt.common']} common queries), computed without "
      "pairing R0 and R1 on the same images, so it overstates the true error; it is NOT a significance test. Seed range "
      "only reflects training noise. The rare slice has 308 queries and is noisy.\n")
print("wrote tables/table2_selective_loss")

# ---------------------------------------------------------------- table 3: matched budget (CLIP, both text towers)
mrows = []
for name in ("CLIP + BERT", "CLIP + pretrained text"):
    for s in ("R12", "R13", "R2"):
        r = {"Setup": name, "id": s, "Strategy": NAMES[s], "Original words / image": round(by(name, s)["words"].mean(), 2)}
        for stem, lab in (("alt.all.R@5", "All queries"), ("alt.entity.R@5", "Name queries"),
                          ("alt.common.R@5", "Common concepts"), ("alt.rare.R@5", "Rare concepts")):
            a = 100 * matched(name, s, stem)
            r[lab] = f"{a.mean():+.1f} [{a.min():+.1f}, {a.max():+.1f}]"
        r["Random curve covers this budget"] = "yes" if s != "R2" else "no (gap 2.15 to 10.76 words)"
        mrows.append(r)
t3 = pd.DataFrame(mrows)
t3.to_csv(TAB / "table3_matched_budget.csv", index=False)
write(TAB / "table3_matched_budget.md", md(t3, index=False) + "\n\nAdvantage over random retention at the same number "
      "of original words per image, in percentage points of the R1→R0 gap: mean over 3 seeds [min, max]. Above 0 = "
      "better than keeping that much original text at random. The random curve has points at 0 (R1), 0.54 (R4) and "
      "2.15 (R5) words, plus R0 (10.76 words, recovery 1). R2 (5.4 words) falls in the gap between R5 and R0: the "
      "true random curve is concave, so the straight line used here lies below it and R2's advantage is overstated. "
      "Treat R2 as unmatched. Zero-shot benchmarks are left out: for the pretrained tower R0 and R1 differ by under "
      "0.01 on Flickr and COCO, so a recovery ratio is meaningless there (see table 1 for the absolute values). "
      "SigLIP has only R4 and R13, no random curve, so it has no matched-budget row (table 1 has recovery).\n")
print("wrote tables/table3_matched_budget")

# ---------------------------------------------------------------- figure 1: retrieval by strategy
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
for ax, (enc, ti, name) in zip(axes, SETUPS):
    ss = [s for s in ORDER if not by(name, s).empty]
    x = np.arange(len(ss))
    for j, (stem, hatch) in enumerate([("alt.all.R@5", None), ("alt.entity.R@5", "///")]):
        m = [mean_sd(name, s, stem)[0] for s in ss]
        e = [mean_sd(name, s, stem)[1] for s in ss]
        ax.bar(x + (j - 0.5) * 0.4, m, 0.4, yerr=e, capsize=1, color=[color(s) for s in ss], hatch=hatch,
               edgecolor="white", lw=0)
    lo = min(mean_sd(name, "R1", "alt.all.R@5")[0], mean_sd(name, "R1", "alt.entity.R@5")[0])
    hi = max(mean_sd(name, "R0", "alt.all.R@5")[0], mean_sd(name, "R0", "alt.entity.R@5")[0])
    ax.set_ylim(lo - 0.05, hi + 0.03)
    ax.set_xticks(x, [NAMES[s] for s in ss], rotation=55, ha="right")
    ax.set_title(name)
    ax.set_ylabel("Text-to-image R@5" if ax is axes[0] else "")
fig.legend(handles=[Patch(facecolor="#999999", label="All queries"),
                    Patch(facecolor="#999999", hatch="///", edgecolor="white", label="Name queries")],
           frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Retrieval of the original alt-text after training on each caption set (mean ± SD, 3 seeds)", fontsize=8.5, y=1.02)
fig.tight_layout()
save(fig, "fig1_retrieval_by_strategy")

# ---------------------------------------------------------------- figure 2: how much is lost, by slice
fig, ax = plt.subplots(figsize=(5.2, 2.5))
w = 0.26
for i, (enc, ti, name) in enumerate(SETUPS):
    vals, err = [], []
    for k in SLICES:
        loss = 100 * (R0[name][f"m.{k}.R@5"] - by(name, "R1")[f"m.{k}.R@5"]) / R0[name][f"m.{k}.R@5"]
        vals.append(loss.mean())
        err.append([loss.mean() - loss.min(), loss.max() - loss.mean()])
    xs = np.arange(len(SLICES)) + (i - 1) * w
    ax.bar(xs, vals, w, yerr=np.array(err).T, capsize=1.5, color=SETUP_COLOR[name], label=name)
ax.set_xticks(range(len(SLICES)), [f"{lab}\n(n={N[k]:,})" for k, lab in SLICES.items()])
ax.set_ylabel("R@5 lost with LLaMA-3\ncaptions only (% of R0)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
ax.set_title("Error bars: range over 3 seeds", fontsize=6.5, loc="right", y=-0.32)
save(fig, "fig2_loss_by_slice")

# ---------------------------------------------------------------- figure 3: recovery vs budget
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
for col, (enc, ti, name) in enumerate(SETUPS):
    for row, (stem, lab) in enumerate((("alt.all.R@5", "All queries"), ("alt.entity.R@5", "Name queries"))):
        ax = axes[row, col]
        xs, ys = [0.0], [0.0]
        for c in CURVE[1:]:
            if not by(name, c).empty:
                xs.append(by(name, c)["words"].mean())
                ys.append(recovery(name, c, stem).mean() * 100)
        x0 = by(name, "R0")["words"].mean()
        ax.plot(xs, ys, "-o", color=COLOR["random"], ms=3.5, lw=1.2, label="Random retention (measured)", zorder=2)
        ax.plot([xs[-1], x0], [ys[-1], 100.0], "--", color=COLOR["random"], lw=0.9, zorder=1,
                label="Straight line to R0 (no measured point)")
        ax.plot([x0], [100.0], "o", color=COLOR["random"], ms=3.5, zorder=2)
        for s in ("R12", "R13", "R2"):
            if by(name, s).empty:
                continue
            v = recovery(name, s, stem) * 100
            ax.errorbar(by(name, s)["words"].mean(), v.mean(), yerr=v.std(ddof=1), fmt="o", color=color(s), ms=4.5,
                        capsize=2, label=NAMES[s], zorder=3)
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_xticks([0, 0.1, 0.3, 1, 3, 10], ["0", "0.1", "0.3", "1", "3", "10"])
        ax.axhline(0, lw=0.6, color="#999999")
        ax.axhline(100, lw=0.6, color="#999999", ls="--")
        if row == 0:
            ax.set_title(name)
        if col == 0:
            ax.set_ylabel(f"{lab}\nrecovery (%)")
        if row == 1:
            ax.set_xlabel("Original words per image")
h, l = axes[0, 1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Share of the LLaMA-3 loss recovered, against how much original text each strategy keeps", fontsize=8.5, y=1.0)
fig.tight_layout()
save(fig, "fig3_recovery_vs_budget")

# ---------------------------------------------------------------- figure 4: matched-budget advantage
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.5), sharey=True)
order = ["R12", "R13", "R2"]
for ax, (stem, lab) in zip(axes, (("alt.all.R@5", "All queries"), ("alt.entity.R@5", "Name queries"))):
    for i, name in enumerate(("CLIP + BERT", "CLIP + pretrained text")):
        xs = np.arange(len(order)) + (i - 0.5) * 0.38
        a = {s: 100 * matched(name, s, stem) for s in order}
        ax.bar(xs, [a[s].mean() for s in order], 0.38, color=SETUP_COLOR[name], label=name)
        for xi, s in zip(xs, order):
            ax.scatter([xi] * len(a[s]), a[s], s=5, color="black", zorder=3)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(range(len(order)), [NAMES[s].replace(" ", "\n", 1) for s in order])
    ax.set_title(lab)
    ax.axvspan(1.5, 2.5, color="#eeeeee", zorder=0)
axes[0].set_ylabel("Advantage over random retention\nat the same budget (% of gap)")
for ax in axes:
    ax.text(2, ax.get_ylim()[0] * 0.8, "not matched\n(see table 3)", ha="center", va="center", fontsize=6)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("LLM fusion and names-appended fall below random retention", fontsize=8.5, y=1.03)
fig.tight_layout()
save(fig, "fig4_matched_budget_advantage")

# ---------------------------------------------------------------- figure 5: the trade-off
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
for col, (enc, ti, name) in enumerate(SETUPS):
    for row, (stem, lab) in enumerate((("zeroshot.flickr.t2i_R@5", "Flickr30k"), ("zeroshot.coco.t2i_R@5", "COCO"))):
        ax = axes[row, col]
        curve = [s for s in ("R1", "R4", "R5", "R0") if not by(name, s).empty]
        ax.plot([mean_sd(name, s, stem)[0] for s in curve], [mean_sd(name, s, "alt.entity.R@5")[0] for s in curve],
                "-o", color=COLOR["random"], ms=3.5, lw=1.2, label="Random retention", zorder=2)
        for s in curve:
            if s in ("R0", "R1"):
                ax.annotate(NAMES[s].replace("LLaMA-3 captions only", "LLaMA-3 only").replace("Original alt-text", "Original"),
                            (mean_sd(name, s, stem)[0], mean_sd(name, s, "alt.entity.R@5")[0]), fontsize=6.3,
                            xytext=(4, -7) if s == "R0" else (4, 3), textcoords="offset points")
        for s in ("R12", "R13", "R2"):
            if not by(name, s).empty:
                ax.scatter(mean_sd(name, s, stem)[0], mean_sd(name, s, "alt.entity.R@5")[0], color=color(s), s=22,
                           zorder=3, label=NAMES[s])
        ax.set_xlabel(f"{lab} text-to-image R@5 (zero-shot)")
        ax.set_ylabel("Name-query R@5 (alt-text)" if col == 0 else "")
        if row == 0:
            ax.set_title(name)
h, l = axes[0, 1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Name retrieval against generic zero-shot retrieval (mean of 3 seeds)", fontsize=8.5, y=1.0)
fig.tight_layout()
save(fig, "fig5_tradeoff_names_vs_benchmarks")

print("\nKey numbers (mean of 3 seeds, alt-text R@5 all / names):")
for enc, ti, name in SETUPS:
    print(" ", name)
    for s in ORDER:
        if not by(name, s).empty:
            print(f"    {s:4s} {mean_sd(name, s, 'alt.all.R@5')[0]:.3f} / {mean_sd(name, s, 'alt.entity.R@5')[0]:.3f}"
                  f"   words {by(name, s)['words'].mean():.2f}")
