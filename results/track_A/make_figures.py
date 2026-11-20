"""Track A (Experiment 1: information loss in real LLaMA-3 recaptions) figures and tables.

    python results/track_A/make_figures.py

Reads results/track_A/data/ (the c-e0 outputs from the store, the 100-row hand-check sheet and the per-name
hand-check judgments) and writes figures (PNG + PDF) to figures/ and tables (CSV + Markdown) to tables/.
Experiment 4 (the generational test) will be added here when its run finishes.
"""
import ast
import json
import math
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
FLORENCE = {"names": 0.1425, "rare": 0.0760}  # Track C, plain Generation-1 captions (results/track_C)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote figures/" + name)


def md(df, floatfmt=".3f"):
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write(path, text):
    path.write_text(text, encoding="utf-8")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


e0 = json.loads((DATA / "e0.json").read_text())
bins = pd.read_csv(DATA / "e0_bins.csv")
sheet = pd.read_csv(DATA / "e0_recaptions.csv")
names = pd.read_csv(DATA / "handcheck_names.csv")
intro = pd.read_csv(DATA / "handcheck_introduced.csv")

# ---------------------------------------------------------------- table A1: headline (automatic, 203k pairs)
t1 = pd.DataFrame([
    ["Caption pairs", f"{e0['n_rows']:,}", ""],
    ["Names kept (pairs whose alt-text has a name)", f"{100 * e0['entity_retention']:.1f}%",
     f"n = {e0['n_with_entity']:,}"],
    ["Rare nouns kept (pairs whose alt-text has one)", f"{100 * e0['rare_noun_retention']:.1f}%",
     f"n = {e0['n_with_rare']:,}"],
    ["Mean length, words: alt-text / recaption", f"{e0['alt_stats']['mean_len']:.1f} / {e0['mean_len']:.1f}", ""],
    ["Distinct bigrams share: alt-text / recaption",
     f"{e0['alt_stats']['distinct2']:.2f} / {e0['distinct2']:.2f}", "lower = more repetitive wording"],
    ["Vocabulary: alt-text / recaption", f"{e0['alt_stats']['vocab']:,} / {e0['vocab']:,}", ""],
], columns=["Measure (automatic)", "Value", "Note"])
t1.to_csv(TAB / "tableA1_e0_automatic.csv", index=False)
write(TAB / "tableA1_e0_automatic.md", md(t1) + "\n\nRecap-DataComp-1B file train-00100 (rows not used for any "
      "image in the study): original web alt-text vs the dataset's LLaMA-3-based recaption. The automatic "
      "introduced-name rate (52.8%) is not reported: the hand check shows it is dominated by detector noise.\n")
print("wrote tables/tableA1_e0_automatic")

# ---------------------------------------------------------------- table A2: the hand check
real = names[names.is_name == "y"]
flag = names[names.detected == "flagged"]
flag_real = real[real.detected == "flagged"]
missed = real[real.detected == "missed"]
kept = lambda d: int((d.kept == "y").sum())


def auto_kept_rate():
    """The automatic measure on the same 100 rows: a flagged alt-text name counts as kept only if exactly the
    same string is among the recaption's detected names."""
    k = n = 0
    for r in sheet.itertuples(index=False):
        a, c = set(ast.literal_eval(r.alt_names)), set(ast.literal_eval(r.recaption_names))
        n += len(a)
        k += len(a & c)
    return k, n


ak, an = auto_kept_rate()
rows = []
for label, d in [("Automatic measure, same 100 rows (all flagged items)", None),
                 ("Flagged items that are real names", flag_real),
                 ("Names the detector missed", missed),
                 ("All real names (flagged + missed)", real)]:
    if d is None:
        k, n = ak, an
    else:
        k, n = kept(d), len(d)
    lo, hi = wilson(k, n)
    rows.append([label, k, n, f"{100 * k / n:.1f}%", f"{100 * lo:.0f}–{100 * hi:.0f}%"])
t2 = pd.DataFrame(rows, columns=["Names in the alt-text", "Kept", "Total", "Kept %", "95% CI (Wilson)"])
t2.to_csv(TAB / "tableA2_handcheck_names.csv", index=False)
n_flag_junk = int((flag.is_name == "n").sum())
false_loss = flag_real[(flag_real.kept == "y")]
write(TAB / "tableA2_handcheck_names.md", md(t2) + f"\n\nHand check of the 100-row sample (judgments in "
      f"data/handcheck_names.csv). Of {len(flag)} items the detector flagged as names, {n_flag_junk} "
      f"({100 * n_flag_junk / len(flag):.0f}%) are not names (product descriptions, fragments, common words). "
      f"{len(false_loss)} real names were kept but counted as lost because the flagged phrase carried extra words "
      f"(e.g. 'opi the color to watch nlz21' vs 'OPI'). The detector missed {len(missed)} real names "
      f"({100 * len(missed) / len(real):.0f}% of all real names), mostly brands.\n")
print("wrote tables/tableA2_handcheck_names")

vc = intro.verdict.value_counts()
t3 = pd.DataFrame({"Verdict": vc.index, "Count": vc.values})
t3.to_csv(TAB / "tableA3_handcheck_introduced.csv", index=False)
write(TAB / "tableA3_handcheck_introduced.md", md(t3) + f"\n\n{len(intro)} names the automatic measure flagged "
      "as introduced by the recaption (not in the alt-text), in the 100-row sample. Too few to estimate a rate; "
      "two are clear brand hallucinations that contradict the alt-text (Hikvision → 'DREAMBOX', "
      "Karbonn → 'Nokia').\n")
print("wrote tables/tableA3_handcheck_introduced")

# the hand-check sheet with its three columns filled in from the judgments
filled = sheet.copy()
fill_cols = ["names_really_lost (y/n)", "introduced_really_wrong (y/n)", "note"]
filled[fill_cols] = filled[fill_cols].astype(object).fillna("")
for i in filled.index:
    r = real[real.row == i]
    if len(r) == 0:
        v = ""
    elif (r.kept == "n").all():
        v = "y"
    elif (r.kept == "y").all():
        v = "n"
    else:
        v = "partial"
    filled.at[i, "names_really_lost (y/n)"] = v
    it = intro[intro.row == i]
    filled.at[i, "introduced_really_wrong (y/n)"] = "; ".join(f"{a}: {b}" for a, b in zip(it.name, it.verdict))
    notes = names[(names.row == i) & names.note.notna()]
    filled.at[i, "note"] = "; ".join(f"{a}: {b}" for a, b in zip(notes.name, notes.note))
filled["checked_by"] = np.where(filled["names_really_lost (y/n)"].ne("") | filled["note"].ne(""),
                                "drafted by Claude, approved by Ahsan (2026-11-19)", "")
filled.to_csv(TAB / "e0_recaptions_handcheck_filled.csv", index=False)
print("wrote tables/e0_recaptions_handcheck_filled")

# ---------------------------------------------------------------- figure A1: retention by concept frequency
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for kind, col, lab in [("noun", "#7570b3", "Nouns"), ("entity", "#d95f02", "Names")]:
    b = bins[bins.kind == kind]
    ax.plot(b.log2_freq_bin, 100 * b.retention, "-o", color=col, ms=3.5, lw=1.3, label=lab)
ax.set_xticks(range(0, 11, 2), [f"{2 ** k:,}" for k in range(0, 11, 2)])
ax.set_xlabel("Occurrences of the concept in the alt-texts (log scale)")
ax.set_ylabel("% of mentions kept by the recaption")
ax.legend(frameon=False, loc="upper left")
ax.set_title("Rare concepts are lost most often")
save(fig, "figA1_retention_by_frequency")

# ---------------------------------------------------------------- figure A2: headline retention
fig, ax = plt.subplots(figsize=(3.5, 2.4))
lab = ["LLaMA-3 recaptions\n(Recap-DataComp)", "Florence-2 recaptions\n(our Track C loop)"]
x = np.arange(2)
nm = [100 * e0["entity_retention"], 100 * FLORENCE["names"]]
rn = [100 * e0["rare_noun_retention"], 100 * FLORENCE["rare"]]
ax.bar(x - 0.18, nm, 0.36, color="#d95f02", label="Names kept")
ax.bar(x + 0.18, rn, 0.36, color="#7570b3", label="Rare nouns kept")
for i in range(2):
    ax.text(i - 0.18, nm[i] + 0.4, f"{nm[i]:.1f}%", ha="center", fontsize=6.5)
    ax.text(i + 0.18, rn[i] + 0.4, f"{rn[i]:.1f}%", ha="center", fontsize=6.5)
k, n = kept(real), len(real)
lo, hi = wilson(k, n)
ax.errorbar(-0.18, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="D", color="black",
            ms=3.5, capsize=2, label=f"Names kept, hand check (n={n})")
ax.set_xticks(x, lab)
ax.set_ylabel("% of the alt-text's concepts\nstill in the caption")
ax.legend(frameon=False, fontsize=6.5, loc="upper right")
ax.set_ylim(0, max(35, 100 * hi + 3))
ax.set_title("Recaptioning keeps few names and rare nouns")
save(fig, "figA2_retention_headline")

# ---------------------------------------------------------------- figure A3: caption style
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9))
for ax, (a, b, t) in zip(axes, [(e0["alt_stats"]["mean_len"], e0["mean_len"], "Mean length (words)"),
                                (e0["alt_stats"]["distinct2"], e0["distinct2"], "Distinct-bigram share")]):
    ax.bar([0, 1], [a, b], color=["#222222", "#a0a0a0"], width=0.6)
    ax.set_xticks([0, 1], ["Alt-text", "Recaption"])
    ax.set_title(t)
    for i, v in enumerate([a, b]):
        ax.text(i, v * 1.02, f"{v:.2f}" if v < 1 else f"{v:.1f}", ha="center", fontsize=6.5)
fig.subplots_adjust(wspace=0.45)
fig.suptitle("Recaptions are 5× longer, with a far smaller share of distinct word pairs", fontsize=8.5, y=1.12)
save(fig, "figA3_caption_style")

# ================================================================ Experiment 4: the generational test
gens = pd.read_csv(DATA / "exp4_capmetrics.csv")
loss = pd.read_csv(DATA / "exp4_finetune_loss.csv")
ARM = {"gen_lr": ("Strong fine-tune (lr 2e-5)", "#d95f02"), "gen_base": ("Gentle fine-tune (lr 2e-6)", "#1b9e77")}
MODE = {"plain": ("-", "o", "plain"), "anchored": ("--", "s", "anchored")}

t4 = gens.copy()
t4["arm"] = t4["loop"].map(lambda l: ARM[l][0])
t4["names kept %"] = (100 * t4.entity_retention).round(1)
t4["rare nouns kept %"] = (100 * t4.rare_noun_retention).round(1)
t4["mean length"] = t4.mean_len.round(2)
t4["distinct-2"] = t4.distinct2.round(3)
t4 = t4[["arm", "gen", "mode", "names kept %", "rare nouns kept %", "vocab", "mean length", "distinct-2"]]
t4.to_csv(TAB / "tableA4_generations.csv", index=False)
write(TAB / "tableA4_generations.md", md(t4, floatfmt=".2f") + "\n\n20,000 training images, 3 generations: each "
      "generation's captioner is fine-tuned on the previous generation's own captions, then recaptions the images. "
      "Plain captions: all 20,000 images; anchored: the 4,138 images with names to anchor. Retention is measured on "
      "the 3,539 images whose alt-text has a name (769 with a rare noun).\n")
print("wrote tables/tableA4_generations")

fl = loss.groupby(["loop", "captioner_gen"]).loss.agg(first="first",
                                                       last10=lambda v: v.iloc[-10:].mean()).reset_index()
fl["arm"] = fl["loop"].map(lambda l: ARM[l][0])
fl["trained on"] = np.where(fl.captioner_gen == 0, "alt-text mix", "its own previous captions")
fl = fl[["arm", "captioner_gen", "trained on", "first", "last10"]].rename(
    columns={"captioner_gen": "captioner", "first": "loss at step 1", "last10": "loss, last 10 logs"})
fl.to_csv(TAB / "tableA5_finetune_loss.csv", index=False)
write(TAB / "tableA5_finetune_loss.md", md(fl) + "\n\nCaptioning loss during each generation's fine-tune "
      "(312 steps). On its own previous captions the loss starts near 0.2, against ~1.8 on alt-text: the model "
      "already reproduces its own output, so the fine-tune changes little and later generations copy the first.\n")
print("wrote tables/tableA5_finetune_loss")

# figure A4: retention across generations
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
for ax, col, title in zip(axes, ["entity_retention", "rare_noun_retention"], ["Names kept", "Rare nouns kept"]):
    for loop, (lab_arm, c) in ARM.items():
        for mode, (ls, mk, lab_mode) in MODE.items():
            d = gens[(gens["loop"] == loop) & (gens["mode"] == mode)].sort_values("gen")
            ax.plot(d.gen, 100 * d[col], ls=ls, marker=mk, color=c, ms=3.5, lw=1.2, label=f"{lab_arm}, {lab_mode}")
    ax.set_xticks([1, 2, 3], ["Gen 1", "Gen 2", "Gen 3"])
    ax.set_ylabel("% of the alt-text's concepts in the caption")
    ax.set_ylim(0, 105)
    ax.set_title(title)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(wspace=0.35)
fig.suptitle("Retention does not fall across generations, even with a 10× stronger fine-tune", fontsize=8.5, y=1.02)
save(fig, "figA4_generations_retention")

# figure A5: caption vocabulary and length across generations
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
for ax, col, title, rel in zip(axes, ["vocab", "mean_len"], ["Vocabulary (relative to Gen 1)", "Mean length (words)"],
                               [True, False]):
    for loop, (lab_arm, c) in ARM.items():
        for mode, (ls, mk, lab_mode) in MODE.items():
            d = gens[(gens["loop"] == loop) & (gens["mode"] == mode)].sort_values("gen")
            y = 100 * d[col] / d[col].iloc[0] if rel else d[col]
            ax.plot(d.gen, y, ls=ls, marker=mk, color=c, ms=3.5, lw=1.2, label=f"{lab_arm}, {lab_mode}")
    ax.set_xticks([1, 2, 3], ["Gen 1", "Gen 2", "Gen 3"])
    ax.set_title(title)
    ax.set_ylabel("% of Gen 1" if rel else "words")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(wspace=0.3)
fig.suptitle("Plain captions stay stable; anchored captions get shorter and use fewer words each generation",
             fontsize=8.5, y=1.02)
save(fig, "figA5_generations_vocab_length")

print(f"\nHand check: real names kept {k}/{n} = {100 * k / n:.1f}% (CI {100 * lo:.0f}-{100 * hi:.0f}%); "
      f"automatic on the same rows {ak}/{an} = {100 * ak / an:.1f}%; flagged items that are not names "
      f"{n_flag_junk}/{len(flag)}")
