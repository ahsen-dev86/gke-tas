"""Member C: the evaluation harness. Called automatically after every training run.

Held-out retrieval on the 20,000 test images, three query sets:
  alt       the original alt-text of each image (favours alt-text style)
  template  one style-neutral query per concept, "a photo of {concept}"; MAIN queries for comparing fixes
  aistyle   alt-text rewritten in AI-caption style by a separate LLM (c-rewrite); used if present
Metric: hit@K of each relevant image ranked against all NON-relevant test images.
Slices: entity, rare noun, number, text-in-image (if OCR slice exists), common, all.
Zero-shot benchmarks: any bench/<encoder>/<name>.npz prepared by `c-bench` (ImageNet bins, Rendered SST2,
Let It Wag!, COCO, Flickr30K).
Returns (metrics dict, per-concept DataFrame) — the per-concept table feeds the statistics (c-stats).
"""
import json

import numpy as np
import pandas as pd
import torch

from gke.data.gen0 import load_meta
from gke.log import log
from gke.text import concepts as C

TEMPLATE = "a photo of {}."


def _hits_against_nonrel(scores, rel_mask, ks):
    """scores: (n,) for one query; rel_mask: bool (n,). Each relevant item ranked against non-relevant ones."""
    nonrel = np.sort(scores[~rel_mask])
    rel = scores[rel_mask]
    higher = len(nonrel) - np.searchsorted(nonrel, rel, side="right")
    return {k: (higher < k).astype(np.float32) for k in ks}


def concept_auc(scores, rel_mask):
    """Each relevant item's share of non-relevant items scored below it, averaged (ROC AUC). Unlike R@k against
    10,000 images it degrades gracefully when the labels miss relevant images (an alt-text that never mentions a
    chair still shows one), so it is the label-tolerant measure for name-only queries."""
    nonrel = np.sort(scores[~rel_mask])
    if not len(nonrel) or not rel_mask.any():
        return float("nan")
    return float((np.searchsorted(nonrel, scores[rel_mask], side="left") / len(nonrel)).mean())


def style_query_sets(cfg, store, t):
    """Style check (docs/STYLE_CHECK.md): query each test image with an AI caption of that same image, so the
    query's style matches a model trained on AI captions instead of one trained on alt-text.
      llava     the dataset's LLaMA-3 recaption of the test image (every test image)
      florence  our Generation-0 Florence-2 caption of the test image (the 2,000 images of a-gen0-check)
    Missing queries are None: those images are left out of that query set's metrics."""
    out = {}
    if "llava" in cfg.eval.query_sets and "llava" in t:
        out["llava"] = [q if isinstance(q, str) and q.strip() else None for q in t["llava"]]
    if "florence" in cfg.eval.query_sets:
        p = store.pull(f"captions/{cfg.caption.loop_name}/gen0/check.parquet")
        if p:
            q = pd.read_parquet(p).set_index("key")["caption"]
            out["florence"] = [q.get(k) for k in t["key"]]
    return out


NEAR_DUPS = "analysis/revision/near_dups.parquet"


def near_dup_keep(cfg, store, keys):
    """Bool mask over test keys: True = no training image within cosine eval.dedup_threshold (CLIP image
    embeddings). None when the near-duplicate table has not been built yet (gke r-revision --step dedup)."""
    p = store.pull(NEAR_DUPS)
    if not p:
        return None
    d = pd.read_parquet(p).set_index("key")["max_cos"]
    thr = float(cfg.eval.get("dedup_threshold", 0.95))
    return np.array([d.get(k, 0.0) < thr for k in keys])


def per_image_retrieval(tower, queries, V, slices, ks, dev):
    """Query i should retrieve test image i. R@k = own image within the top k of all test images; AUC = share of
    the other test images scored below the own image. Rows whose query is None are skipped."""
    idx = np.array([i for i, q in enumerate(queries) if q is not None])
    have = np.zeros(len(queries), bool)
    have[idx] = True
    hits = {k: np.zeros(len(queries), np.float32) for k in ks}
    auc = np.zeros(len(queries), np.float32)
    n_img = V.shape[0]
    T = tower.encode([queries[i] for i in idx], dev) if len(idx) else None
    for a in range(0, len(idx), 1024):
        rows = idx[a:a + 1024]
        s = (T[a:a + 1024] @ V.T).cpu().numpy()
        own = s[np.arange(len(rows)), rows]
        higher = (s > own[:, None]).sum(1)
        for k in ks:
            hits[k][rows] = higher < k
        auc[rows] = 1 - higher / max(1, n_img - 1)
    out = {}
    for sl, m in slices.items():
        m = m & have
        out[sl] = ({f"R@{k}": float(hits[k][m].mean()) if m.any() else None for k in ks}
                   | {"AUC": float(auc[m].mean()) if m.any() else None, "n": int(m.sum())})
    return out


def test_table(cfg, store):
    meta = load_meta(store, "test")
    con = C.load(store, "concepts")
    vocab = C.load(store, "vocab")
    t = meta.merge(con, on="key", how="left")
    real = set(vocab.loc[vocab["real"], "concept"])
    rare = set(vocab.loc[vocab["rare"], "concept"])
    t["has_entity"] = t["ents"].map(lambda es: any("e:" + e in real for e in es))
    t["has_rare"] = t["nouns"].map(lambda ns: any("n:" + n in rare for n in ns))
    t["common"] = ~t["has_entity"] & ~t["has_rare"]
    ocr = store.pull("data/gen0/ocr_test.parquet")
    if ocr:
        o = pd.read_parquet(ocr)
        t = t.merge(o[["key", "ocr_words"]], on="key", how="left")
        t["has_text"] = t["ocr_words"].fillna(0) >= 3
    return t, vocab


def evaluate(cfg, store, tower, encoder, dev):
    from gke.train.embed import load_emb
    ks = [int(k) for k in cfg.eval.ks]
    emb, keys = load_emb(store, encoder, "test")
    V = torch.from_numpy(emb).to(dev).float()
    t, vocab = test_table(cfg, store)
    t = t.set_index("key").loc[keys].reset_index()
    metrics, per_concept = {}, []
    slices = {"all": np.ones(len(t), bool), "entity": t["has_entity"].to_numpy(), "rare": t["has_rare"].to_numpy(),
              "number": t["has_number"].fillna(False).to_numpy(), "common": t["common"].to_numpy()}
    if "has_text" in t:
        slices["text"] = t["has_text"].to_numpy()

    # per-image queries: alt and aistyle, plus the style check's caption-style queries (see style_query_sets)
    qsets = {"alt": t["alt"].tolist()}
    ai = store.pull("eval/queries/aistyle_test.parquet")
    if ai and "aistyle" in cfg.eval.query_sets:
        q = pd.read_parquet(ai).set_index("key")["query"]
        qsets["aistyle"] = [q.get(k, a) for k, a in zip(t["key"], t["alt"])]
    qsets.update(style_query_sets(cfg, store, t))
    for name, queries in qsets.items():
        metrics[name] = per_image_retrieval(tower, queries, V, slices, ks, dev)

    # per-concept template queries
    if "template" in cfg.eval.query_sets:
        f0 = dict(zip(vocab["concept"], vocab["f0"]))
        real = set(vocab.loc[vocab["real"], "concept"])
        surface = {}
        members = {}
        for i, r in enumerate(t.itertuples(index=False)):
            for e in r.ents:
                c = "e:" + e
                if c in real:
                    members.setdefault(c, []).append(i)
                    surface.setdefault(c, e)
            for n in r.nouns:
                c = "n:" + n
                if c in real:
                    members.setdefault(c, []).append(i)
                    surface.setdefault(c, n)
        mn = int(cfg.eval.min_concept_images)
        cons = [c for c, ix in members.items() if len(set(ix)) >= mn]
        T = tower.encode([TEMPLATE.format(surface[c]) for c in cons], dev)
        S = (T @ V.T).cpu().numpy() if len(cons) else np.zeros((0, len(t)))
        rare_set = set(vocab.loc[vocab["rare"], "concept"])
        keep = near_dup_keep(cfg, store, t["key"].tolist())  # None until r-revision --step dedup has run
        for j, c in enumerate(cons):
            mask = np.zeros(len(t), bool)
            mask[list(set(members[c]))] = True
            h = _hits_against_nonrel(S[j], mask, ks)
            kind = "ent" if c[0] == "e" else ("rare" if c in rare_set else "noun")
            row = {"concept": c, "surface": surface[c], "kind": "ent" if c[0] == "e" else "noun", "group": kind,
                   "f0": f0.get(c, 0), "n_test": int(mask.sum()), "auc": concept_auc(S[j], mask),
                   **{f"hit@{k}": float(h[k].mean()) for k in ks}}
            if keep is not None:  # the same query scored without test images that near-duplicate a training image
                row["n_test_dedup"] = int(mask[keep].sum())
                row["auc_dedup"] = concept_auc(S[j][keep], mask[keep])
            per_concept.append(row)
    pc = pd.DataFrame(per_concept)
    if len(pc):
        pc["bin"] = np.floor(np.log2(pc["f0"].clip(lower=1))).astype(int)
        grp = lambda g: float(pc.loc[pc.group == g, "auc"].mean()) if (pc.group == g).any() else None
        metrics["template"] = {
            "all": {f"R@{k}": float(pc[f"hit@{k}"].mean()) for k in ks} | {"n_concepts": int(len(pc)),
                                                                             "AUC": float(pc["auc"].mean())},
            "entity": {f"R@{k}": float(pc.loc[pc.kind == "ent", f"hit@{k}"].mean()) if (pc.kind == "ent").any() else None
                       for k in ks} | {"AUC": grp("ent"), "n": int((pc.group == "ent").sum())},
            "rare_noun": {"AUC": grp("rare"), "n": int((pc.group == "rare").sum())},
            "common_noun": {"AUC": grp("noun"), "n": int((pc.group == "noun").sum())},
            "by_bin": {int(b): float(g[f"hit@{ks[-1]}"].mean()) for b, g in pc.groupby("bin")},
            "auc_by_bin": {int(b): float(g["auc"].mean()) for b, g in pc.groupby("bin")},
        }
        if "auc_dedup" in pc:
            ok = pc["n_test_dedup"] >= 1
            for name, g in (("entity", "ent"), ("common_noun", "noun"), ("rare_noun", "rare")):
                sel = ok & (pc.group == g)
                metrics["template"][name]["AUC_dedup"] = float(pc.loc[sel, "auc_dedup"].mean()) if sel.any() else None
            metrics["template"]["all"]["AUC_dedup"] = float(pc.loc[ok, "auc_dedup"].mean()) if ok.any() else None
    metrics["zeroshot"] = zero_shot(cfg, store, tower, encoder, dev)
    log(f"[eval] alt R@5 all={metrics['alt']['all'].get('R@5')} entity={metrics['alt']['entity'].get('R@5')} "
        f"| template concepts={len(pc)}")
    for name in [q for q in ("llava", "florence") if q in metrics]:
        m = metrics[name]
        log(f"[eval] {name}-style queries (n={m['all']['n']}): R@5 all={m['all'].get('R@5')} "
            f"entity={m['entity'].get('R@5')} common={m['common'].get('R@5')}")
    if "template" in metrics and "AUC" in metrics["template"]["all"]:
        tm = metrics["template"]
        log(f"[eval] name-only queries AUC: all={tm['all']['AUC']:.4f} names={tm['entity']['AUC']} "
            f"(n={tm['entity']['n']}) rare nouns={tm['rare_noun']['AUC']} (n={tm['rare_noun']['n']}) "
            f"common nouns={tm['common_noun']['AUC']} (n={tm['common_noun']['n']})")
    return metrics, pc


# ---------------- zero-shot benchmarks prepared by c-bench ----------------

def zero_shot(cfg, store, tower, encoder, dev):
    out = {}
    for name in cfg.eval.benchmarks:
        p = store.pull(f"bench/{encoder}/{name}.npz")
        if not p:
            continue
        z = np.load(p, allow_pickle=True)
        V = torch.from_numpy(z["emb"]).to(dev).float()
        meta = json.loads(str(z["meta"]))
        if meta["kind"] == "cls":
            W = []
            for c in meta["classnames"]:
                e = tower.encode([tp.replace("{c}", c).replace("{}", c) for tp in meta["templates"]], dev).mean(0)
                W.append(torch.nn.functional.normalize(e, dim=0))
            pred = (V @ torch.stack(W).T).argmax(1).cpu().numpy()
            acc = pred == z["labels"]
            out[name] = {"top1": float(acc.mean()), "n": int(len(acc))}
            if name == "imagenet1k":
                out[name]["per_class"] = {int(c): float(acc[z["labels"] == c].mean()) for c in np.unique(z["labels"])}
        else:  # retrieval: captions[j] belongs to image cap_img[j]
            T = tower.encode(list(z["captions"]), dev)
            ci = torch.from_numpy(z["cap_img"]).to(dev)
            s = T @ V.T
            r_t2i = (s > s.gather(1, ci[:, None])).sum(1)
            best = torch.full((len(V),), -1e9, device=dev)
            best = best.scatter_reduce(0, ci, s.gather(1, ci[:, None]).squeeze(1), reduce="amax")
            r_i2t = (s.T > best[:, None]).sum(1)
            out[name] = {"t2i_R@1": float((r_t2i < 1).float().mean()), "t2i_R@5": float((r_t2i < 5).float().mean()),
                         "i2t_R@1": float((r_i2t < 1).float().mean()), "i2t_R@5": float((r_i2t < 5).float().mean())}
    return out
