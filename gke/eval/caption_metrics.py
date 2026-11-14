"""Member C: what the captions still say (caption side), and the E0 pilot.

Per caption set vs the Gen-0 alt-text of the same images:
  entity_retention     share of the alt-text's real entities that the caption still mentions
  rare_noun_retention  same for rare nouns
  invented_entity_rate share of the caption's own named entities that are not in the alt-text (check sets only)
  vocab, distinct2, mean_len
"""
import json

import numpy as np
import pandas as pd

from gke import ledger
from gke.log import log
from gke.text import concepts as C


def _retention(alt_sets, cap_sets):
    vals = [len(a & c) / len(a) for a, c in zip(alt_sets, cap_sets) if a]
    return float(np.mean(vals)) if vals else None, len(vals)


def text_stats(texts):
    toks = [t.lower().split() for t in texts]
    bi = [tuple(t[i:i + 2]) for t in toks for i in range(len(t) - 1)]
    return {"vocab": len({w for t in toks for w in t}), "distinct2": len(set(bi)) / max(1, len(bi)),
            "mean_len": float(np.mean([len(t) for t in toks])) if toks else 0.0}


def compare(cfg, alt_con: pd.DataFrame, captions: pd.DataFrame, vocab, with_ner=False):
    """alt_con: key, ents, nouns (alt-text concepts); captions: key, caption."""
    real = set(vocab.loc[vocab["real"], "concept"])
    rare = set(vocab.loc[vocab["rare"], "concept"])
    ent_set = {c[2:] for c in vocab.loc[vocab["kind"] == "ent", "concept"]}
    df = captions.merge(alt_con, on="key")
    cap_sets = C.caption_concepts(df["caption"].tolist(), cfg, ent_set)
    alt_e = [{"e:" + e for e in es} & real for es in df["ents"]]
    alt_r = [{"n:" + n for n in ns} & rare for ns in df["nouns"]]
    m = {}
    m["entity_retention"], m["n_with_entity"] = _retention(alt_e, cap_sets)
    m["rare_noun_retention"], m["n_with_rare"] = _retention(alt_r, cap_sets)
    m.update(text_stats(df["caption"].tolist()))
    df["cap_concepts"] = [sorted(c) for c in cap_sets]
    if with_ner:  # invented entities: NER on the captions themselves
        ex = C.extract(df["caption"].tolist(), cfg)
        alts = df["alt"].map(C.norm).tolist() if "alt" in df else [""] * len(df)
        real_ents = {c[2:] for c in real if c.startswith("e:")}
        # Only names the Gen-0 data knows as real entities count: spaCy also tags product phrases in short captions
        # ("china cabinet", "roasted green beans"), which are not names. A name is invented only if it is not in the
        # alt-text at all, not just missing from the alt-text's own entity list ("honda" in "Honda Accord 2Dr ...").
        names = [[e for e in x["ents"] if e in real_ents] for x in ex]
        inv_lists = [[e for e in ns if not _in_text(e, a)] for ns, a in zip(names, alts)]
        rates = [len(i) / len(ns) for i, ns in zip(inv_lists, names) if ns]
        m["invented_entity_rate"] = float(np.mean(rates)) if rates else 0.0
        m["n_with_name"] = len(rates)
        raw = [len([e for e in x["ents"] if e not in set(es)]) / len(x["ents"])
               for x, es in zip(ex, df["ents"]) if x["ents"]]
        m["invented_entity_rate_raw"] = float(np.mean(raw)) if raw else 0.0  # the old, noisy measure
        df["invented"] = inv_lists
        df["caption_ents"] = [x["ents"] for x in ex]
    return m, df


def _in_text(ent, text):
    """The name, or one of its longer words, appears in the text (both normalised, lower case)."""
    if ent in text:
        return True
    words = set(text.split())
    return any(w in words for w in ent.split() if len(w) >= 4)


def run_capmetrics(cfg, store, loop):
    """Caption-side metrics for every finished generation of a loop -> ledger (kind capmetrics)."""
    con = C.load(store, "concepts")
    vocab = C.load(store, "vocab")
    k = 0
    while True:
        k += 1
        found = False
        for mode in ("plain", "anchored"):
            rel = f"captions/{loop}/gen{k}/{mode}.parquet"
            if not store.exists(rel):
                continue
            found = True
            rid = f"capmetrics__{loop}__gen{k}__{mode}"
            if ledger.has(store, rid):
                continue
            caps = pd.read_parquet(store.pull(rel))
            m, _ = compare(cfg, con, caps[["key", "caption"]], vocab)
            ledger.record(store, cfg, rid, "capmetrics", m, {"loop": loop, "gen": k, "mode": mode})
            log(f"[c-capmetrics] {loop} gen{k} {mode}: entity retention {m['entity_retention']}, "
                f"rare-noun retention {m['rare_noun_retention']}")
        if not found:
            break
    log(f"[c-capmetrics] {loop}: generations 1..{k - 1} measured")


def run_gen0_check(cfg, store, loop):
    """Validation of the Generation-0 captioner on held-out images, and a sheet for hand-checking 200."""
    caps = pd.read_parquet(store.pull(f"captions/{loop}/gen0/check.parquet", required=True))
    con = C.load(store, "concepts")
    vocab = C.load(store, "vocab")
    from gke.data.gen0 import load_meta
    caps = caps[["key", "caption"]].merge(load_meta(store, "test")[["key", "alt"]], on="key")
    m, df = compare(cfg, con, caps, vocab, with_ner=True)
    e0 = store.pull("analysis/e0.json")
    if e0:
        target = json.loads(e0.read_text())["entity_retention"]
        m["e0_target_entity_retention"] = target
        m["calibration_gap"] = m["entity_retention"] - target if m["entity_retention"] is not None else None
    ledger.record(store, cfg, f"gen0check__{loop}", "gen0check", m, {"loop": loop})
    sheet = df.merge(load_meta(store, "test")[["key", "url"]], on="key")
    sheet = sheet.sample(n=min(200, len(sheet)), random_state=0)[["key", "url", "alt", "caption", "caption_ents",
                                                                   "invented"]]
    sheet["invented_ok (y/n)"] = ""
    rel = f"handcheck/gen0_captions_{loop}.csv"
    sheet.to_csv(store.path(rel), index=False)
    store.push(rel)
    log(f"[a-gen0-check] {m}  -> hand-check sheet {rel}")
    return m


def run_e0(cfg, store, n_rows=100000):
    """E0: entity and rare-noun retention between org_caption (alt) and re_caption (LLaMA-3) on raw rows."""
    from huggingface_hub import hf_hub_download
    from gke import env
    name = ("data/preview_data/preview-00000-of-00001.parquet" if cfg.data.use_preview
            else "data/train_data/train-00100-of-04627.parquet")  # a file not used for our images
    df = pd.read_parquet(hf_hub_download(cfg.data.source_repo, name, repo_type="dataset", token=env.secret("HF_TOKEN")),
                         columns=["org_caption", "re_caption"]).head(int(n_rows))
    df = df.dropna()
    ex = C.extract(df["org_caption"].tolist(), cfg)
    con = pd.DataFrame({"key": range(len(df)), "ents": [x["ents"] for x in ex], "nouns": [x["nouns"] for x in ex]})
    # vocabulary of this sample (no website filter here: E0 has no domains)
    from collections import Counter
    cnt = Counter(c for x in ex for c in (["e:" + e for e in x["ents"]] + ["n:" + n for n in x["nouns"]]))
    vocab = pd.DataFrame({"concept": list(cnt), "f0": list(cnt.values())})
    vocab["kind"] = np.where(vocab["concept"].str.startswith("e:"), "ent", "noun")
    vocab["real"] = vocab["concept"].map(lambda c: C.is_real(c, cfg))
    nouns = vocab[(vocab.kind == "noun") & vocab.real]
    thr = float(np.quantile(nouns["f0"], cfg.concepts.rare_noun_quantile)) if len(nouns) else 0
    vocab["rare"] = (vocab.kind == "noun") & vocab.real & (vocab.f0 <= thr)
    caps = pd.DataFrame({"key": range(len(df)), "caption": df["re_caption"].tolist(),
                         "alt": df["org_caption"].tolist()})
    m, mdf = compare(cfg, con, caps, vocab, with_ner=True)
    m["alt_stats"] = text_stats(df["org_caption"].tolist())
    m["n_rows"] = len(df)
    from gke.resume import write_json
    write_json(store.path("analysis/e0.json"), m)
    store.push("analysis/e0.json")
    # Experiment 1: retention by how common a concept is (log2 frequency bins)
    real = set(vocab.loc[vocab["real"], "concept"])
    f0 = dict(zip(vocab["concept"], vocab["f0"]))
    rows = []
    for r in mdf.itertuples(index=False):
        cap = set(r.cap_concepts)
        for c in ["e:" + e for e in r.ents] + ["n:" + n for n in r.nouns]:
            if c in real:
                rows.append((c[0], int(np.floor(np.log2(max(1, f0.get(c, 1))))), c in cap))
    bins = pd.DataFrame(rows, columns=["kind", "log2_freq_bin", "kept"])
    bins = (bins.groupby(["kind", "log2_freq_bin"])["kept"].agg(["size", "mean"])
            .rename(columns={"size": "n_mentions", "mean": "retention"}).reset_index())
    bins["kind"] = bins["kind"].map({"e": "entity", "n": "noun"})
    bins.to_csv(store.path("analysis/e0_bins.csv"), index=False)
    store.push("analysis/e0_bins.csv")
    # a 100-row sheet to check the automated counts by hand (about an hour)
    sheet = mdf.sample(n=min(100, len(mdf)), random_state=0)[["alt", "caption", "ents", "caption_ents", "invented"]]
    sheet = sheet.rename(columns={"caption": "recaption", "ents": "alt_names", "caption_ents": "recaption_names",
                                  "invented": "introduced_names"})
    for col in ("names_really_lost (y/n)", "introduced_really_wrong (y/n)", "note"):
        sheet[col] = ""
    sheet.to_csv(store.path("handcheck/e0_recaptions.csv"), index=False)
    store.push("handcheck/e0_recaptions.csv")
    ledger.record(store, cfg, f"e0__{len(df)}rows", "e0", m, {"file": name})
    log(f"[c-e0] {len(df)} rows: entity retention {m['entity_retention']}, rare-noun retention "
        f"{m['rare_noun_retention']}, introduced-name rate {m.get('invented_entity_rate')} "
        "-> analysis/e0.json, analysis/e0_bins.csv, handcheck/e0_recaptions.csv")
    return m
