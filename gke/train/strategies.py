"""Member B: the dataset builder. Each strategy turns (alt-text archive, AI captions of generation k)
into exactly one training caption per pair, and counts how many alt-text words reached training.

  R0  real            all original alt-text
  R1  replace         all plain AI captions
  R2  accumulate      N pairs sampled from alt-text + plain captions of generations 1..k
  R3/R4/R5/R5b        random retention, rho = 1% / 5% / 20% / 50%
  R6/R7               targeted (lost-tail) retention, rho = 1% / 5%
  R8  anchoring       anchored captions for every image that has anchors
  R10 TAS             targeted 5% keep alt-text, the rest anchored
  R11 random+anchor   random 5% keep alt-text, the rest anchored
  R12 fusion          plain caption + ", ".join(anchors) appended; no generation
  R13 LLM fusion      an LLM merges alt-text and the AI caption (VeCLIP/LaCLIP-style baseline; `b-fuse` first)

Loop "llava" is the external Generation 1 (Recap-DataComp-1B's LLaMA-3 captions); it has no anchored
captions, so only R0-R7, R12 and R13 run on it. Member B uses it to develop before member A's loop exists.
"""
import json

import numpy as np
import pandas as pd

from gke.data.gen0 import load_meta
from gke.log import log
from gke.text import concepts as C

RANDOM = {"R3": 0.01, "R4": 0.05, "R5": 0.20, "R5b": 0.50}
TARGETED = {"R6": 0.01, "R7": 0.05}
ALL = ["R0", "R1", "R2", "R3", "R4", "R5", "R5b", "R6", "R7", "R8", "R10", "R11", "R12", "R13"]


def m_hat(cfg, store) -> float:
    p = store.pull("analysis/m_hat.json")
    if p:
        return float(json.loads(p.read_text())["m_hat"])
    return float(cfg.tas.m_hat)


def plain_captions(cfg, store, loop, gen, rows):
    if loop == "llava":
        if gen != 1:
            raise ValueError("loop 'llava' only has generation 1")
        return rows[["key", "llava"]].rename(columns={"llava": "caption"})
    df = pd.read_parquet(store.pull(f"captions/{loop}/gen{gen}/plain.parquet", required=True))
    return rows[["key"]].merge(df[["key", "caption"]], on="key", how="left")


def anchored_captions(store, loop, gen):
    if loop == "llava":
        raise ValueError("anchored strategies need anchored captions; loop 'llava' has none")
    return pd.read_parquet(store.pull(f"captions/{loop}/gen{gen}/anchored.parquet", required=True))


def _words(s: pd.Series) -> pd.Series:
    return s.fillna("").str.split().str.len()


def targeted_keys(cfg, store, loop, gen, rows, plain, rho, seed):
    """The lost-tail rule: keep originals for images carrying lost, learnable, real concepts, rarest first,
    at most kappa*m_hat images per concept; any budget left is filled at random."""
    budget = int(round(rho * len(rows)))
    vocab = C.load(store, "vocab")
    con = C.load(store, "concepts")
    con = con[con["key"].isin(set(rows["key"]))]
    m = m_hat(cfg, store)
    N = len(rows)
    f0 = dict(zip(vocab["concept"], vocab["f0"]))
    if cfg.tas.naive:
        eligible = set(vocab["concept"])
        cap = int(max(1, cfg.tas.kappa * m))
    else:
        fk = C.caption_counts(cfg, store, loop, gen, plain)
        fk = dict(zip(fk["concept"], fk["fk"]))
        v = vocab[vocab["real"] & (vocab["f0"] >= m)]
        eligible = {c for c in v["concept"] if fk.get(c, 0) < m}
        cap = int(max(1, cfg.tas.kappa * m))
    scored = []
    for r in con.itertuples(index=False):
        cs = [c for c in (["e:" + e for e in r.ents] + ["n:" + n for n in r.nouns]) if c in eligible]
        if cs:
            s = max(np.log(N / max(1, f0.get(c, 1))) for c in cs)
            scored.append((-s, -len(cs), r.key, cs))
    scored.sort()
    used, keep = {}, []
    for _, _, key, cs in scored:
        if len(keep) >= budget:
            break
        if any(used.get(c, 0) < cap for c in cs):
            keep.append(key)
            for c in cs:
                used[c] = used.get(c, 0) + 1
    n_targeted = len(keep)
    if len(keep) < budget:
        rest = rows.loc[~rows["key"].isin(set(keep)), "key"].to_numpy()
        keep += list(np.random.default_rng(seed).choice(rest, budget - len(keep), replace=False))
    info = {"eligible_concepts": len(eligible), "concepts_covered": len(used), "targeted": n_targeted,
            "random_fill": budget - n_targeted, "cap": cap, "m_hat": m}
    log(f"[tas] {loop} gen{gen} rho={rho}: {info}")
    return set(keep), info


def build(cfg, store, loop, gen, strategy, seed=0):
    """-> (DataFrame[key, caption, source, alt_words], info dict)"""
    rows = load_meta(store, "train")[["key", "alt", "llava"]]
    anc = C.load(store, "anchors")[["key", "anchors"]]
    rng = np.random.default_rng(seed * 7919 + gen)
    info = {}
    if strategy == "R0":
        out = rows.assign(caption=rows["alt"], source="alt")
    else:
        plain = plain_captions(cfg, store, loop, gen, rows)
        base = rows.merge(plain, on="key")
        base["source"] = "plain"
        if strategy == "R1":
            out = base
        elif strategy == "R2":
            pools = [rows.assign(caption=rows["alt"], source="alt")]
            for g in range(1, gen + 1):
                pools.append(rows.merge(plain_captions(cfg, store, loop, g, rows), on="key").assign(source=f"gen{g}"))
            pool = pd.concat(pools, ignore_index=True)
            out = pool.iloc[rng.choice(len(pool), len(rows), replace=False)].reset_index(drop=True)
            info["alt_share"] = float((out["source"] == "alt").mean())
        elif strategy in RANDOM or strategy == "R11":
            rho = RANDOM.get(strategy, cfg.tas.rho)
            keep = set(rng.choice(rows["key"].to_numpy(), int(round(rho * len(rows))), replace=False))
            out = _anchor_rest(store, loop, gen, base, keep) if strategy == "R11" else base
            out = _retain(out, keep)
        elif strategy in TARGETED or strategy == "R10":
            rho = TARGETED.get(strategy, cfg.tas.rho)
            keep, info = targeted_keys(cfg, store, loop, gen, rows, plain, rho, seed)
            out = _anchor_rest(store, loop, gen, base, keep) if strategy == "R10" else base
            out = _retain(out, keep)
        elif strategy == "R8":
            out = _anchor_rest(store, loop, gen, base, set())
        elif strategy == "R12":
            out = base.merge(anc, on="key", how="left")
            has = out["anchors"].map(lambda a: isinstance(a, (list, np.ndarray)) and len(a) > 0)
            out.loc[has, "caption"] = out.loc[has, "caption"].str.rstrip(". ") + ". " + \
                out.loc[has, "anchors"].map(lambda a: ", ".join(a))
            out.loc[has, "source"] = "fused"
        elif strategy == "R13":
            f = pd.read_parquet(store.pull(f"captions/{loop}/gen{gen}/fused.parquet", required=True))
            out = base.merge(f[["key", "caption"]].rename(columns={"caption": "fz"}), on="key", how="left")
            out["plain_cap"] = out["caption"]
            out["caption"] = out["fz"].fillna(out["caption"])  # an image the LLM skipped keeps its AI caption
            out = out.drop(columns=["fz"]).assign(source="llmfused")
        else:
            raise ValueError(f"unknown strategy {strategy}")
    out = out.merge(anc, on="key", how="left", suffixes=("", "_a")) if "anchors" not in out else out
    out["alt_words"] = 0
    alt = out["source"] == "alt"
    out.loc[alt, "alt_words"] = _words(out.loc[alt, "caption"])
    ak = out["source"].isin(["anchored", "fused"])
    out.loc[ak, "alt_words"] = out.loc[ak, "anchors"].map(
        lambda a: sum(len(x.split()) for x in a) if isinstance(a, (list, np.ndarray)) else 0).astype(int)
    lf = out["source"] == "llmfused"
    if lf.any():  # original words the LLM carried over: in the alt-text but not in the AI caption it started from
        w = lambda t: set(str(t).lower().split())
        out.loc[lf, "alt_words"] = [len((w(c) & w(a)) - w(p)) for c, a, p in
                                    zip(out.loc[lf, "caption"], out.loc[lf, "alt"], out.loc[lf, "plain_cap"])]
    out = out[["key", "caption", "source", "alt_words"]].dropna(subset=["caption"]).reset_index(drop=True)
    info.update({"n": len(out), "alt_words_per_image": float(out["alt_words"].mean()),
                 "sources": out["source"].value_counts().to_dict()})
    return out, info


def _retain(df, keep):
    df = df.copy()
    m = df["key"].isin(keep)
    df.loc[m, "caption"] = df.loc[m, "alt"]
    df.loc[m, "source"] = "alt"
    return df


def _anchor_rest(store, loop, gen, base, keep):
    a = anchored_captions(store, loop, gen)[["key", "caption"]].rename(columns={"caption": "anch"})
    df = base.merge(a, on="key", how="left")
    m = df["anch"].notna() & ~df["key"].isin(keep)
    df.loc[m, "caption"] = df.loc[m, "anch"]
    df.loc[m, "source"] = "anchored"
    return df.drop(columns=["anch"])
