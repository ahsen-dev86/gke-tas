"""The two human checks (relevance labels and anchored captions): agreement and recomputed AUC. CPU, seconds.

    python results/revision/annotation_analysis.py

Reads data/annotation/ (the filled workbooks of two independent annotators, the private answer key and the
saved scores of the kept CLIP + BERT text towers, seeds 0 and 1) and writes tables/tableA*_*.{csv,md}.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
D, TAB = HERE / "data" / "annotation", HERE / "tables"
RNG = np.random.default_rng(0)
Q = "Does the image show it?"


def md(df):
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def save(df, name, note):
    df.to_csv(TAB / f"{name}.csv", index=False)
    (TAB / f"{name}.md").write_text(md(df) + "\n\n" + note + "\n", encoding="utf-8")
    print(f"\n== {name}\n" + md(df))


# ---------------------------------------------------------------- relevance: agreement
key = pd.read_csv(D / "relevance_key.csv")
a1 = pd.read_excel(D / "relevance_annotator_1_filled.xlsx")[["item_id", Q]].rename(columns={Q: "a1"})
a2 = pd.read_excel(D / "relevance_annotator_2_filled.xlsx")[["item_id", Q]].rename(columns={Q: "a2"})
d = key.merge(a1, on="item_id").merge(a2, on="item_id")
clear = d[(d.a1 != "unsure") & (d.a2 != "unsure")]
rows = [["Relevance (yes / no / unsure)", len(d), f"{(d.a1 == d.a2).mean():.2f}", f"{cohen_kappa_score(d.a1, d.a2):.2f}"],
        ["Relevance, items both answered yes or no", len(clear), f"{(clear.a1 == clear.a2).mean():.2f}",
         f"{cohen_kappa_score(clear.a1, clear.a2):.2f}"]]
b1 = pd.read_excel(D / "anchoring_annotator_1_filled.xlsx")
b2 = pd.read_excel(D / "anchoring_annotator_2_filled.xlsx")
AQ = [c for c in b1.columns if c.startswith("Q")]
for q in AQ:
    x, y = b1[q].astype(str), b2[q].astype(str)
    rows.append([f"Anchoring: {q}", len(x), f"{(x == y).mean():.2f}", f"{cohen_kappa_score(x, y):.2f}"])
save(pd.DataFrame(rows, columns=["Question", "Items", "Raw agreement", "Cohen's kappa"]), "tableA1_agreement",
     "Two annotators, working independently and without the alt-text for the relevance check.")

# ---------------------------------------------------------------- relevance: what the alt-text labels contain
rows = []
for src, g in d.groupby("source"):
    rows.append([src, len(g), f"{(g.a1.eq('yes') & g.a2.eq('yes')).mean():.0%}",
                 f"{(g.a1.eq('yes') | g.a2.eq('yes')).mean():.0%}", f"{(g.a1.eq('no') & g.a2.eq('no')).mean():.0%}"])
save(pd.DataFrame(rows, columns=["Test images", "Images", "Both: shows it", "Either: shows it", "Both: does not"]),
     "tableA2_label_check", "20 names (10 brands or organisations, 10 places), 473 test images.")

# ---------------------------------------------------------------- relevance: AUC on human labels
z = np.load(D / "relevance_scores.npz", allow_pickle=True)
names, keys, runs, S, M = list(z["names"]), list(z["keys"]), list(z["runs"]), z["scores"], z["members"]
kidx = {k: i for i, k in enumerate(keys)}
model = lambda r: ("R0", "-") if "__R0__" in r else (r.split("__")[2], "F" if r.startswith("florence") else "L")
groups = {}
for j, r in enumerate(runs):
    groups.setdefault(model(r), []).append(j)


def labels(name, rule):
    if rule == "alt":
        pos = M[names.index(name)].copy()
        return pos, ~pos
    pos = np.zeros(len(keys), bool)
    drop = np.zeros(len(keys), bool)
    for r in d[d.name == name].itertuples():
        i = kidx[r.key]
        if rule == "strict":  # positive only if both say yes; disagreements and unsure are left out
            if r.a1 == "yes" and r.a2 == "yes":
                pos[i] = True
            elif not (r.a1 == "no" and r.a2 == "no"):
                drop[i] = True
        else:  # lenient: positive if either says yes
            pos[i] = r.a1 == "yes" or r.a2 == "yes"
    return pos, ~pos & ~drop  # images nobody annotated count as negatives


def auc(s, pos, neg):
    n = np.sort(s[neg])
    return float((np.searchsorted(n, s[pos], side="left") / len(n)).mean())


def table(rule, subset=None):
    keep = [n for n in names if labels(n, rule if rule != "alt" else "alt")[0].sum() >= 3
            and (subset is None or n in subset)]
    A = {m: np.array([np.mean([auc(S[j][names.index(n)], *labels(n, rule)) for j in js]) for n in keep])
         for m, js in groups.items()}

    def gap(cap):
        diff = A[("R1", cap)] - A[("R0", "-")]
        bs = [diff[RNG.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        return f"{diff.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"
    return keep, [len(keep), f"{A[('R0', '-')].mean():.3f}", f"{A[('R1', 'F')].mean():.3f}",
                  f"{A[('R1', 'L')].mean():.3f}", gap("F"), gap("L")]


strict_names, strict_row = table("strict")
_, lenient_row = table("lenient")
_, alt_row = table("alt")
_, alt_same = table("alt", set(strict_names))
rows = [["Alt-text labels, all 20 names"] + alt_row,
        ["Alt-text labels, the names kept under strict human labels"] + alt_same,
        ["Human labels, strict (both annotators say yes)"] + strict_row,
        ["Human labels, lenient (either says yes)"] + lenient_row]
save(pd.DataFrame(rows, columns=["Labels", "Names", "R0 AUC", "Florence-2 R1 AUC", "LLaMA-3 R1 AUC",
                                 "Florence-2: R1 − R0 [95% CI]", "LLaMA-3: R1 − R0 [95% CI]"]),
     "tableA3_auc_on_human_labels",
     "CLIP + BERT, kept text towers of seeds 0 and 1 (AUC averaged over the two). A name is used only if it has "
     "at least 3 positive images under that labelling. Strict: unsure answers and disagreements are left out. Test "
     "images that nobody annotated count as negatives. Intervals: bootstrap over names. Names kept under strict "
     f"labels: {', '.join(strict_names)}.")

# ---------------------------------------------------------------- anchoring check
rows = []
for q in AQ:
    x, y = b1[q].astype(str), b2[q].astype(str)
    for v in sorted(set(x) | set(y)):
        rows.append([q, v, int((x == v).sum()), int((y == v).sum()), int(((x == v) & (y == v)).sum())])
save(pd.DataFrame(rows, columns=["Question", "Answer", "Annotator 1", "Annotator 2", "Both"]),
     "tableA4_anchoring_check", "100 training images with an anchored Florence-2 caption, drawn at random among "
     "images whose alt-text has a name.")
