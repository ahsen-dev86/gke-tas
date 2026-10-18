"""Concepts in captions: named entities and nouns, junk filters, frequencies, anchors.

Owned by member C, used by everyone. Outputs (built once, shared through the store):
  data/gen0/concepts.parquet  key, ents (normalised), ents_surface, nouns (lemmas), has_number
  data/gen0/vocab.parquet     concept, kind (ent|noun), f0 (train alt-texts mentioning it), n_domains, real, rare
  data/gen0/anchors.parquet   key, anchors (list), prefix ("Badshahi Mosque, Lahore:")
  derived/<loop>/gen<k>/concept_counts.parquet   concept, fk (train AI captions mentioning it)

A concept is written "e:<entity>" or "n:<noun lemma>".
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from gke.log import log

CONCEPTS = "data/gen0/concepts.parquet"
VOCAB = "data/gen0/vocab.parquet"
ANCHORS = "data/gen0/anchors.parquet"

# Words that describe the photo or the web page, not the scene. Never anchors or tail concepts.
STOP_NOUNS = set("""image images photo photos picture pictures stock vector illustration illustrations
icon icons clipart clip art background backgrounds wallpaper wallpapers file files jpg jpeg png gif
view views design designs template templates logo logos item items product products sale shop
size sizes color colors colour colours style styles idea ideas thing things way ways type types
top bottom side front back left right new best free set sets pack pack piece pieces""".split())

_ENT_OK = re.compile(r"^[a-z][a-z .'&\-]*[a-z]$")
_JUNK = re.compile(r"(\.(jpe?g|png|gif|webp|html?)\b)|https?|www|\d")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().strip(" .,:;!?\"'()[]"))


@lru_cache(None)
def _nlp(model: str, with_ner: bool = True):
    import spacy
    disable = ["parser"] + ([] if with_ner else ["ner"])
    return spacy.load(model, disable=disable)


def is_real(concept: str, cfg) -> bool:
    kind, _, text = concept.partition(":")
    if len(text) < cfg.concepts.min_len or _JUNK.search(text):
        return False
    if kind == "n":
        return text.isalpha() and text not in STOP_NOUNS
    return (bool(_ENT_OK.match(text)) and len(text.split()) <= 4 and " - " not in text
            and text.split()[0] not in {"none", "null", "nan", "the", "a", "an"})


def extract(texts, cfg):
    """spaCy pass over alt-texts -> list of dicts (entities, noun lemmas, has_number)."""
    nlp = _nlp(cfg.concepts.spacy_model, True)
    labels = set(cfg.concepts.ent_labels)
    out = []
    for doc in nlp.pipe(texts, batch_size=int(cfg.concepts.batch_size), n_process=int(cfg.concepts.n_process)):
        ents, surf = [], []
        for e in doc.ents:
            if e.label_ in labels:
                n = norm(e.text)
                if n and n not in ents:
                    ents.append(n)
                    surf.append(e.text.strip(" .,:;"))
        nouns = []
        for t in doc:
            if t.pos_ == "NOUN" and t.is_alpha:
                lem = t.lemma_.lower()
                if lem not in nouns:
                    nouns.append(lem)
        has_num = any(t.like_num for t in doc) or any(e.label_ == "CARDINAL" for e in doc.ents)
        out.append({"ents": ents, "ents_surface": surf, "nouns": nouns, "has_number": bool(has_num)})
    return out


def build_gen0(cfg, store):
    """Concepts of every Gen-0 alt-text, the vocabulary with f0 and junk flags, and the anchors."""
    from gke.data.gen0 import load_meta
    if store.pull(CONCEPTS) and store.pull(VOCAB) and store.pull(ANCHORS):
        log("[concepts] already built")
        return
    meta = load_meta(store)
    log(f"[concepts] spaCy over {len(meta)} alt-texts")
    ex = pd.DataFrame(extract(meta["alt"].tolist(), cfg))
    con = pd.concat([meta[["key", "split", "domain"]], ex], axis=1)
    con.drop(columns=["domain", "split"]).to_parquet(store.path(CONCEPTS), index=False)

    train = con[con["split"] == "train"]
    rows = []
    for kind, col in (("e", "ents"), ("n", "nouns")):
        s = train[["key", "domain", col]].explode(col).dropna(subset=[col])
        g = s.groupby(col).agg(f0=("key", "nunique"), n_domains=("domain", "nunique")).reset_index()
        g["concept"] = kind + ":" + g[col]
        g["kind"] = "ent" if kind == "e" else "noun"
        rows.append(g[["concept", "kind", "f0", "n_domains"]])
    vocab = pd.concat(rows, ignore_index=True)
    vocab["real"] = vocab["concept"].map(lambda c: is_real(c, cfg)) & (vocab["n_domains"] >= cfg.concepts.min_domains)
    nouns = vocab[(vocab["kind"] == "noun") & vocab["real"]]
    thr = float(np.quantile(nouns["f0"], cfg.concepts.rare_noun_quantile)) if len(nouns) else 0
    vocab["rare"] = (vocab["kind"] == "noun") & vocab["real"] & (vocab["f0"] <= thr)
    vocab.to_parquet(store.path(VOCAB), index=False)
    log(f"[concepts] vocabulary: {len(vocab)} concepts, {int(vocab['real'].sum())} real; rare-noun f0 <= {thr:g}")

    build_anchors(cfg, store, con, vocab)
    for rel in (CONCEPTS, VOCAB, ANCHORS):
        store.push(rel)


def build_anchors(cfg, store, con, vocab):
    real = set(vocab.loc[vocab["real"], "concept"])
    rare = set(vocab.loc[vocab["rare"], "concept"])
    f0 = dict(zip(vocab["concept"], vocab["f0"]))
    k = int(cfg.concepts.max_anchors)
    keys, anchors, prefixes = [], [], []
    for r in con.itertuples(index=False):
        a = [s for e, s in zip(r.ents, r.ents_surface) if "e:" + e in real]
        rn = sorted([n for n in r.nouns if "n:" + n in rare], key=lambda n: f0.get("n:" + n, 0))
        a = list(dict.fromkeys(a + rn))[:k]
        keys.append(r.key)
        anchors.append(a)
        prefixes.append(cfg.concepts.anchor_template.format(anchors=", ".join(a)) if a else "")
    df = pd.DataFrame({"key": keys, "anchors": anchors, "prefix": prefixes})
    df.to_parquet(store.path(ANCHORS), index=False)
    log(f"[concepts] anchors for {(df['prefix'] != '').mean():.0%} of images")


def load(store, what):
    rel = {"concepts": CONCEPTS, "vocab": VOCAB, "anchors": ANCHORS}[what]
    return pd.read_parquet(store.pull(rel, required=True))


# ---------- matching concepts inside AI captions ----------

_TOK = re.compile(r"[a-z][a-z'&\-]*")


def _ngrams(text: str, n_max=5):
    toks = _TOK.findall(text.lower())
    grams = set()
    for n in range(1, n_max + 1):
        for i in range(len(toks) - n + 1):
            grams.add(" ".join(toks[i:i + n]))
    return grams


def caption_concepts(texts, cfg, ent_set):
    """For each caption: the set of concepts it mentions, as e:/n: strings.
    Entities are matched as word n-grams against the alt-text entity list; nouns via spaCy lemmas."""
    nlp = _nlp(cfg.concepts.spacy_model, False)
    out = []
    for text, doc in zip(texts, nlp.pipe(texts, batch_size=int(cfg.concepts.batch_size),
                                          n_process=int(cfg.concepts.n_process))):
        s = {"n:" + t.lemma_.lower() for t in doc if t.pos_ == "NOUN" and t.is_alpha}
        s |= {"e:" + g for g in _ngrams(text) if g in ent_set}
        out.append(s)
    return out


def caption_counts(cfg, store, loop: str, gen: int, captions: pd.DataFrame):
    """fk(c): how many training captions of generation k mention concept c (cached in the store)."""
    rel = f"derived/{loop}/gen{gen}/concept_counts.parquet"
    p = store.pull(rel)
    if p:
        return pd.read_parquet(p)
    vocab = load(store, "vocab")
    ents = {c[2:] for c in vocab.loc[vocab["kind"] == "ent", "concept"]}
    sets = caption_concepts(captions["caption"].tolist(), cfg, ents)
    from collections import Counter
    cnt = Counter(c for s in sets for c in s)
    df = pd.DataFrame({"concept": list(cnt), "fk": list(cnt.values())})
    df.to_parquet(store.path(rel), index=False)
    store.push(rel)
    return df
