"""Figures for the revision (style-free test on the 53 hand-checked names). CPU, about a minute.

    python results/revision/make_figures.py
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
sys.argv = [sys.argv[0]]
with contextlib.redirect_stdout(io.StringIO()):
    A = runpy.run_path(str(HERE / "analyze.py"))
group_vals, boot_mean, budget = A["group_vals"], A["boot_mean"], A["budget"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("wrote figures/" + name)


# ---- figure R1: the gap R1 - R0 in every setup, names vs common nouns, 95% concept-bootstrap CIs
cells = [("clip-bert", "F", "CLIP + BERT\nFlorence-2"), ("clip-bert", "L", "CLIP + BERT\nLLaMA-3"),
         ("clip-pretrained", "F", "CLIP + pretr. text\nFlorence-2"), ("clip-pretrained", "L", "CLIP + pretr. text\nLLaMA-3"),
         ("siglip-bert", "F", "SigLIP + BERT\nFlorence-2"), ("siglip-bert", "L", "SigLIP + BERT\nLLaMA-3 (1 seed)")]
fig, ax = plt.subplots(figsize=(7.0, 2.5))
for j, (group, lab, col) in enumerate((("ent", "Names (53, hand-checked)", "#d95f02"),
                                       ("noun", "Common nouns (730)", "#7570b3"))):
    est, lo, hi = [], [], []
    for setup, cap, _ in cells:
        e, l, h, _ = boot_mean(group_vals([(setup, cap, "R0"), (setup, cap, "R1")], group), lambda m: m[1] - m[0])
        est.append(e), lo.append(e - l), hi.append(h - e)
    x = np.arange(len(cells)) + (j - 0.5) * 0.36
    ax.bar(x, est, 0.36, color=col, label=lab)
    ax.errorbar(x, est, yerr=[lo, hi], fmt="none", ecolor="black", lw=0.8, capsize=2)
ax.axhline(0, color="black", lw=0.7)
ax.set_xticks(range(len(cells)), [c[2] for c in cells])
ax.set_ylabel("AUC change, synthetic-only\nvs alt-text model (R1 − R0)")
ax.legend(frameon=False, loc="lower left")
ax.set_title("Style-free name-only queries: synthetic captions cost names in every setup")
save(fig, "figR1_gap_by_setup")

# ---- figure R2: recovery of the name gap against original words kept (Florence-2, CLIP + BERT)
setup, cap = "clip-bert", "F"
curve = ["R1", "R3", "R4", "R5", "R5b", "R0"]
others = [("R8", "Anchoring", "s"), ("R11", "Random 5% + anchoring", "D"), ("R10", "TAS", "^"),
          ("R12", "Names appended", "v"), ("R13", "LLM fusion", "X")]
fig, ax = plt.subplots(figsize=(3.5, 2.6))


def rec(s):
    v = group_vals([(setup, cap, "R0"), (setup, cap, "R1"), (setup, cap, s)], "ent")
    e, l, h, _ = boot_mean(v, lambda m: (m[2] - m[1]) / (m[0] - m[1]))
    return e, e - l, h - e


xs = [budget(setup, cap, s) for s in curve]
ys = [0 if s == "R1" else 1 if s == "R0" else rec(s)[0] for s in curve]
ax.plot(np.log1p(xs), ys, "-o", color="#999999", ms=3, lw=1.2, label="Random retention", zorder=1)
for s, lab, m in others:
    e, l, h = rec(s)
    ax.errorbar(np.log1p(budget(setup, cap, s)), e, yerr=[[l], [h]], fmt=m, ms=5, capsize=2, lw=0.8, label=lab)
ticks = [0, 0.5, 1, 2, 5, 10]
ax.set_xticks(np.log1p(ticks), [str(t) for t in ticks])
ax.set_xlabel("Original alt-text words kept per image (log scale)")
ax.set_ylabel("Share of the name gap recovered")
ax.axhline(0, color="black", lw=0.5)
ax.axhline(1, color="black", lw=0.5, ls=":")
ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
ax.set_title("Florence-2, CLIP + BERT, style-free names")
save(fig, "figR2_name_recovery_vs_budget")

# ---- figure R3: retrieval by query style, all three seeds (replaces the two-seed style-check figure)
runs = A["runs"]
MODELS = [("-", "R0", "Original alt-text", "#222222"), ("F", "R1", "Florence captions only", "#1b9e77"),
          ("F", "R4", "Florence + 5% alt-text", "#66c2a5"), ("F", "R13", "Florence, LLM fusion", "#a6dba0"),
          ("L", "R1", "LLaMA captions only", "#d95f02"), ("L", "R4", "LLaMA + 5% alt-text", "#fc8d62"),
          ("L", "R13", "LLaMA, LLM fusion", "#fdbf6f")]
QUERY = {"m.alt.all.R@5": "Alt-text queries", "m.florence.all.R@5": "Florence-style queries",
         "m.llava.all.R@5": "LLaMA-style queries"}
fig, ax = plt.subplots(figsize=(7.0, 2.6))
w = 0.26
for j, (col, qlab) in enumerate(QUERY.items()):
    xs = np.arange(len(MODELS)) + (j - 1) * w
    vals = []
    for i, (cap, s, _, _) in enumerate(MODELS):
        r = runs[(runs.setup == "clip-bert") & (runs.cap == cap) & (runs["x.strategy"] == s)][col]
        vals.append(r.mean())
        ax.scatter([xs[i]] * len(r), r, s=4, color="black", zorder=3)
    ax.bar(xs, vals, w, label=qlab, color=["#4d4d4d", "#1b9e77", "#d95f02"][j], alpha=0.9)
ax.set_xticks(range(len(MODELS)), [m[2] for m in MODELS], rotation=20, ha="right")
ax.set_ylabel("Text-to-image R@5")
ax.set_ylim(0, 0.9)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
ax.set_title("For each query style, the model trained in that style retrieves best")
save(fig, "figR3_retrieval_by_query_style")

# ---- seed spread of the style-free name gap (printed for the manuscript)
for setup in ("clip-bert", "clip-pretrained", "siglip-bert"):
    for cap in ("F", "L"):
        gaps = []
        for seed in (0, 1, 2):
            def one(strategy):
                loop = "gen0" if strategy == "R0" else {"F": "florence_main", "L": "llava"}[cap]
                r = runs[(runs.setup == setup) & (runs["x.loop"] == loop) & (runs["x.strategy"] == strategy)
                         & (runs["x.seed"] == seed)]["run_id"].tolist()
                if not r:
                    return None
                pc = A["pc_table"](r[0])
                return pc.loc[[c for c in pc.index if c in A["NAME_FILTER"]], "auc"].mean()
            a, b = one("R0"), one("R1")
            if a is not None and b is not None:
                gaps.append(b - a)
        print(f"seed spread {setup} {cap}: name gap per seed {np.round(gaps, 3)}")
