"""Member C: the paper's figures from the analysis tables -> figures/*.png (+ the data behind each, as CSV).

  fig1_erosion          R1 minus R0 per knowledge slice, by generation (H1a, H1b)
  fig2_caption_side     entity and rare-noun retention of the captions, plain vs anchored, by generation
  fig3_dose_response    recovery vs alt-text words per image; random retention as a curve, other fixes as points (H4b)
  fig4_fix_map          recovery of each fix on each knowledge slice at the last generation (H5)
  fig5_simulation       targeted-minus-random recovery advantage by retention budget and condition (T1)
Run `c-stats` first. Figures use a fixed categorical order, one y-axis each, and direct labels.
"""
import json

import numpy as np
import pandas as pd

from gke import ledger
from gke.log import log

# Reference palette (categorical slots in fixed order; sequential blue ramp). See the README if swapped.
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"

SLICES = [("alt.entity", "Named entities"), ("alt.rare", "Rare nouns"), ("alt.number", "Numbers"),
          ("template.all", "Concepts (template queries)"), ("alt.common", "Common objects")]
RANDOM = ["R3", "R4", "R5", "R5b"]


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_facecolor(SURF)


def _save(fig, store, name, data: pd.DataFrame):
    fig.patch.set_facecolor(SURF)
    fig.tight_layout()
    fig.savefig(store.path(f"figures/{name}.png"), dpi=200)
    data.to_csv(store.path(f"figures/{name}.csv"), index=False)
    import matplotlib.pyplot as plt
    plt.close(fig)
    log(f"[c-figures] figures/{name}.png")


def _last_word(ax, xs, ys, text, color):
    """Direct label at the end of a line, in ink (the line beside it carries the colour)."""
    if len(xs):
        ax.annotate(text, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)


def erosion(store, train: pd.DataFrame, loop):
    import matplotlib.pyplot as plt
    r1 = train[(train["x.strategy"] == "R1") & (train["x.loop"] == loop)]
    r0 = train[train["x.strategy"] == "R0"]
    if not len(r1) or not len(r0):
        return
    rows = []
    for key, label in SLICES:
        col = f"m.{key}.R@5"
        if col not in train or r0[col].isna().all():
            continue
        base = pd.to_numeric(r0[col], errors="coerce").mean()
        g = r1.groupby("x.gen")[col].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
        for gen, v in g.items():
            rows.append({"slice": label, "gen": int(gen), "drop_vs_R0": float(v - base)})
    d = pd.DataFrame(rows)
    if not len(d):
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, (label, g) in enumerate(d.groupby("slice", sort=False)):
        g = g.sort_values("gen")
        ax.plot(g["gen"], 100 * g["drop_vs_R0"], color=CAT[i], linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURF, markeredgewidth=1.5, label=label)
        _last_word(ax, g["gen"].tolist(), (100 * g["drop_vs_R0"]).tolist(), label, CAT[i])
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax, f"Recall@5 change vs. real captions (R1, loop {loop})", "Generation", "Change in R@5 (points)")
    ax.set_xticks(sorted(d["gen"].unique()))
    _save(fig, store, "fig1_erosion", d)


def caption_side(store, cap: pd.DataFrame, loop):
    import matplotlib.pyplot as plt
    c = cap[cap["x.loop"] == loop]
    if not len(c):
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    out = []
    for ax, (col, title) in zip(axes, [("m.entity_retention", "Named entities kept"),
                                         ("m.rare_noun_retention", "Rare nouns kept")]):
        for i, mode in enumerate(["plain", "anchored"]):
            g = c[c["x.mode"] == mode].sort_values("x.gen")
            y = 100 * pd.to_numeric(g[col], errors="coerce")
            ax.plot(g["x.gen"], y, color=CAT[i], linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURF, markeredgewidth=1.5, label=f"{mode} captions")
            out += [{"metric": title, "mode": mode, "gen": int(a), "pct": float(b)} for a, b in zip(g["x.gen"], y)]
        _style(ax, title, "Generation", "% of alt-text items still mentioned" if ax is axes[0] else "")
        ax.set_ylim(0, 100)
        ax.set_xticks(sorted(c["x.gen"].astype(int).unique()))
    axes[0].legend(frameon=False, fontsize=8)
    _save(fig, store, "fig2_caption_side", pd.DataFrame(out))


def dose_response(store, rec: pd.DataFrame, metric="rec.template.all.R@5"):
    import matplotlib.pyplot as plt
    if metric not in rec or not len(rec):
        return
    last = rec[rec["gen"] == rec["gen"].max()]
    last = last.groupby("strategy", as_index=False)[[metric, "alt_words_per_image"]].mean()
    rnd = last[last["strategy"].isin(RANDOM)].sort_values("alt_words_per_image")
    oth = last[~last["strategy"].isin(RANDOM + ["R0", "R1"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(rnd["alt_words_per_image"], rnd[metric], color=CAT[0], linewidth=2, marker="o", markersize=6,
            markeredgecolor=SURF, markeredgewidth=1.5, label="Random retention (R3-R5b)")
    for _, r in rnd.iterrows():
        ax.annotate(r["strategy"], (r["alt_words_per_image"], r[metric]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=7, color=INK2)
    for _, r in oth.iterrows():
        is_tas = r["strategy"] == "R10"
        ax.scatter(r["alt_words_per_image"], r[metric], s=70 if is_tas else 40, zorder=3,
                   color=CAT[1] if is_tas else CAT[2], edgecolor=SURF, linewidth=1.5)
        ax.annotate("TAS (R10)" if is_tas else r["strategy"], (r["alt_words_per_image"], r[metric]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.axhline(1, color=INK2, linewidth=0.8, linestyle=":")
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax, "Recovery vs. alt-text used (last generation)", "Alt-text words per training image",
           "Recovery (0 = R1, 1 = R0)")
    _save(fig, store, "fig3_dose_response", last)


def fix_map(store, rec: pd.DataFrame):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    if not len(rec):
        return
    last = rec[rec["gen"] == rec["gen"].max()]
    cols = [(f"rec.{k}.R@5", lab) for k, lab in SLICES if f"rec.{k}.R@5" in last]
    order = [s for s in ["R2", "R3", "R4", "R5", "R5b", "R6", "R7", "R8", "R10", "R11", "R12"] if s in set(last["strategy"])]
    m = last.groupby("strategy")[[c for c, _ in cols]].mean().reindex(order)
    if m.empty:
        return
    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.4, 0.38 * len(order) + 1.4))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    v = m.to_numpy(dtype=float)
    im = ax.imshow(np.clip(v, 0, 1), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if not np.isnan(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cols)), [lab for _, lab in cols], rotation=20, ha="right", fontsize=8, color=INK2)
    ax.set_yticks(range(len(order)), ["TAS (R10)" if s == "R10" else s for s in order], fontsize=8, color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(order)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2)  # 2px surface gap between cells
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.set_label("Recovery (clipped to 0-1 for colour; cells show the value)", fontsize=7, color=INK2)
    ax.set_title("Which fix protects which knowledge (last generation)", loc="left", fontsize=11,
                 color=INK, fontweight="bold")
    _save(fig, store, "fig4_fix_map", m.reset_index())


def simulation(store, sim: pd.DataFrame):
    import matplotlib.pyplot as plt
    if not len(sim):
        return
    d = sim.groupby(["condition", "rho"], as_index=False)["advantage"].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (cond, g) in enumerate(d.groupby("condition", sort=False)):
        g = g.sort_values("rho")
        x = 100 * g["rho"]
        ax.plot(x, g["advantage"], color=CAT[i], linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURF, markeredgewidth=1.5, label=cond)
        _last_word(ax, x.tolist(), g["advantage"].tolist(), cond, CAT[i])
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(sorted(100 * d["rho"].unique()), [f"{v:g}%" for v in sorted(100 * d["rho"].unique())])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax, "Simulation: targeted minus random recovery", "Original captions kept (rho)", "Recovery advantage")
    _save(fig, store, "fig5_simulation", d)


def run(cfg, store):
    import matplotlib
    matplotlib.use("Agg")
    df = ledger.collect(store)
    loop = cfg.caption.loop_name
    if len(df):
        train = df[df["kind"] == "train"]
        if len(train):
            erosion(store, train, loop)
        cap = df[df["kind"] == "capmetrics"]
        if len(cap):
            caption_side(store, cap, loop)
    p = store.pull("analysis/recovery.csv")
    if p:
        rec = pd.read_csv(p)
        if "loop" in rec:
            rec = rec[rec["loop"] == loop]
        dose_response(store, rec)
        fix_map(store, rec)
    p = store.pull("analysis/sim.csv")
    if p:
        simulation(store, pd.read_csv(p))
    store.push("figures")
    log("[c-figures] done -> figures/ (PNG + the CSV behind each)")
