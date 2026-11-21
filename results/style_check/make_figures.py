"""Style check: is the measured loss knowledge or caption style? Figures and tables.

    python results/style_check/make_figures.py

Reads data/style_runs.csv (the 14 `sty`-tagged runs from the store's ledger: CLIP image tower, BERT text tower,
seeds 0 and 1) and writes figures (PNG + PDF) to figures/ and tables (CSV + Markdown) to tables/.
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

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})

# model id -> (label, colour); "F" = trained on Florence-2 captions, "L" = on LLaMA-3 captions
MODELS = {
    "R0": ("Original alt-text", "#222222"),
    "F-R1": ("Florence captions only", "#1b9e77"),
    "F-R4": ("Florence + 5% alt-text", "#66c2a5"),
    "F-R13": ("Florence, LLM fusion", "#a6dba0"),
    "L-R1": ("LLaMA captions only", "#d95f02"),
    "L-R4": ("LLaMA + 5% alt-text", "#fc8d62"),
    "L-R13": ("LLaMA, LLM fusion", "#fdbf6f"),
}
QUERY = {"alt": "Alt-text queries", "florence": "Florence-style queries", "llava": "LLaMA-style queries"}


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


d = pd.read_csv(DATA / "style_runs.csv")
d["model"] = np.where(d["x.strategy"] == "R0", "R0",
                      d["x.loop"].map({"florence_main": "F", "llava": "L"}) + "-" + d["x.strategy"])
g = d.groupby("model")


def stat(col):
    return g[col].mean(), g[col].min(), g[col].max()


def cell(col, m, pct=False):
    mean, lo, hi = stat(col)
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return f"{f(mean[m])} [{f(lo[m])}, {f(hi[m])}]"


# ---------------------------------------------------------------- table S1: retrieval by query style
rows = []
for m, (lab, _) in MODELS.items():
    rows.append([lab] + [cell(f"m.{q}.all.R@5", m) for q in QUERY] + [cell("m.llava.entity.R@5", m)])
t1 = pd.DataFrame(rows, columns=["Trained on", "Alt-text queries", "Florence-style queries (n=2,000)",
                                 "LLaMA-style queries", "LLaMA-style, name slice"])
t1.to_csv(TAB / "tableS1_retrieval_by_query_style.csv", index=False)
write(TAB / "tableS1_retrieval_by_query_style.md", md(t1) + "\n\nText-to-image R@5 on the 10,000 held-out images, "
      "mean [min, max] over seeds 0 and 1. Each query is a caption of the image it should retrieve, written in "
      "one style: the image's original alt-text, our Florence-2 caption of it (only the 2,000 images of the "
      "Generation-0 check have one), or the dataset's LLaMA-3 recaption of it. For each query style, the model "
      "trained in that style wins (alt-text: R0; Florence-style: Florence captions only; LLaMA-style: LLaMA "
      "captions only).\n")
print("wrote tables/tableS1_retrieval_by_query_style")

# ---------------------------------------------------------------- table S2: name-only queries (style-free)
names, common, allc = stat("m.template.entity.AUC")[0], stat("m.template.common_noun.AUC")[0], \
    stat("m.template.all.AUC")[0]
rows = []
for m, (lab, _) in MODELS.items():
    rows.append([lab, cell("m.template.entity.AUC", m), f"{names[m] - names['R0']:+.3f}",
                 cell("m.template.common_noun.AUC", m), f"{common[m] - common['R0']:+.3f}",
                 cell("m.template.all.AUC", m)])
t2 = pd.DataFrame(rows, columns=["Trained on", "Names AUC", "Names vs R0", "Common nouns AUC",
                                 "Common nouns vs R0", "All concepts AUC"])
t2.to_csv(TAB / "tableS2_name_only_auc.csv", index=False)
n_ent = int(d["m.template.entity.n"].iloc[0])
n_com = int(d["m.template.common_noun.n"].iloc[0])
write(TAB / "tableS2_name_only_auc.md", md(t2) + f"\n\nStyle-free queries \"a photo of {{concept}}.\" for every "
      f"concept with at least 5 test images: {n_ent} names (places, organisations, brands, products, works, events) "
      f"and {n_com} common nouns. AUC = share of non-relevant test images scored below each relevant one, averaged "
      "(0.5 = chance); it tolerates images whose alt-text does not mention the concept. Mean [min, max] over seeds "
      "0 and 1. No rare noun has 5 test images, so rare nouns are not in this table.\n")
print("wrote tables/tableS2_name_only_auc")

# recovery of the name and common-noun gaps by the two fixes
rows = []
for cap, lab in (("F", "Florence-2"), ("L", "LLaMA-3")):
    for fix, flab in (("R4", "Random 5% alt-text"), ("R13", "LLM fusion")):
        rec = lambda s: (s[f"{cap}-{fix}"] - s[f"{cap}-R1"]) / (s["R0"] - s[f"{cap}-R1"])
        gap_c = common["R0"] - common[f"{cap}-R1"]
        rows.append([lab, flab, f"{names['R0'] - names[f'{cap}-R1']:.3f}", f"{100 * rec(names):.0f}%",
                     f"{gap_c:+.3f}", f"{100 * rec(common):.0f}%" if abs(gap_c) > 0.01 else "n/a (no gap)",
                     f"{common[f'{cap}-{fix}'] - common[f'{cap}-R1']:+.3f}"])
t3 = pd.DataFrame(rows, columns=["Captioner", "Fix", "Name gap (R0 − R1)", "Name gap recovered",
                                 "Common-noun gap (R0 − R1)", "Common gap recovered", "Common nouns vs R1"])
t3.to_csv(TAB / "tableS3_fixes_on_style_free_queries.csv", index=False)
write(TAB / "tableS3_fixes_on_style_free_queries.md", md(t3) + "\n\nOn the style-free name-only queries (AUC, mean of "
      "seeds 0 and 1). Recovered = (fix − R1) / (R0 − R1). With Florence-2 captions there is no common-noun gap to "
      "recover; LLM fusion lowers common-noun AUC below the AI-caption-only model with both captioners.\n")
print("wrote tables/tableS3_fixes_on_style_free_queries")

# ---------------------------------------------------------------- figure S1: retrieval by query style
fig, ax = plt.subplots(figsize=(7.0, 2.6))
order = list(MODELS)
w = 0.26
for j, (q, qlab) in enumerate(QUERY.items()):
    col = f"m.{q}.all.R@5"
    xs = np.arange(len(order)) + (j - 1) * w
    ax.bar(xs, [g[col].mean()[m] for m in order], w, label=qlab,
           color=["#4d4d4d", "#1b9e77", "#d95f02"][j], alpha=0.9)
    for i, m in enumerate(order):
        pts = d[d.model == m][col]
        ax.scatter([xs[i]] * len(pts), pts, s=4, color="black", zorder=3)
ax.set_xticks(range(len(order)), [MODELS[m][0] for m in order], rotation=20, ha="right")
ax.set_ylabel("Text-to-image R@5")
ax.set_ylim(0, 0.9)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
ax.set_title("For each query style, the model trained in that style retrieves best")
save(fig, "figS1_retrieval_by_query_style")

# ---------------------------------------------------------------- figure S2: names vs common nouns (the key figure)
fig, ax = plt.subplots(figsize=(7.0, 2.6))
w = 0.38
for j, (col, lab, hatch) in enumerate([("m.template.entity.AUC", f"Names (n={n_ent})", None),
                                       ("m.template.common_noun.AUC", f"Common nouns (n={n_com})", "///")]):
    xs = np.arange(len(order)) + (j - 0.5) * w
    ax.bar(xs, [g[col].mean()[m] for m in order], w, color=[MODELS[m][1] for m in order], hatch=hatch,
           edgecolor="white", lw=0, label=lab)
    for i, m in enumerate(order):
        pts = d[d.model == m][col]
        ax.scatter([xs[i]] * len(pts), pts, s=4, color="black", zorder=3)
ax.axhline(names["R0"], color="#222222", lw=0.7, ls="--")
ax.axhline(common["R0"], color="#222222", lw=0.7, ls=":")
ax.set_xticks(range(len(order)), [MODELS[m][0] for m in order], rotation=20, ha="right")
ax.set_ylabel("AUC, name-only queries\n(0.5 = chance)")
ax.set_ylim(0.70, 0.87)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="#999999", label=f"Names (n={n_ent})"),
                   Patch(facecolor="#999999", hatch="///", edgecolor="white", label=f"Common nouns (n={n_com})")],
          frameon=False, ncol=2, loc="upper right")
ax.set_title("Style-free name-only queries: AI-caption models lose names more than common objects")
save(fig, "figS2_name_only_auc")

# ---------------------------------------------------------------- figure S3: the gap, names vs common
fig, ax = plt.subplots(figsize=(3.5, 2.4))
mods = ["F-R1", "L-R1"]
x = np.arange(len(mods))
gn = [names[m] - names["R0"] for m in mods]
gc = [common[m] - common["R0"] for m in mods]
ax.bar(x - 0.18, gn, 0.36, color="#d95f02", label="Names")
ax.bar(x + 0.18, gc, 0.36, color="#7570b3", label="Common nouns")
for i, m in enumerate(mods):
    for col, off, base in (("m.template.entity.AUC", -0.18, names["R0"]),
                           ("m.template.common_noun.AUC", 0.18, common["R0"])):
        pts = d[d.model == m][col] - base
        ax.scatter([i + off] * len(pts), pts, s=5, color="black", zorder=3)
ax.axhline(0, color="black", lw=0.7)
ax.set_xticks(x, ["Trained on Florence-2\ncaptions", "Trained on LLaMA-3\ncaptions"])
ax.set_ylabel("AUC difference from the\nalt-text model")
ax.legend(frameon=False, loc="lower left")
ax.set_title("The knowledge loss is selective: names drop most")
save(fig, "figS3_selective_gap")

print("\nName-only AUC (mean): " + ", ".join(f"{m} names {names[m]:.3f} common {common[m]:.3f}" for m in order))
