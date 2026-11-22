"""Manuscript revision (reviewer items B1-B4): near-duplicate check, re-evaluation of the kept style-check text
towers without near-duplicates, and one zip of everything the revision analysis needs.

    python -m gke r-revision --step dedup     # test images that near-duplicate a training image (GPU, ~1 min)
    python -m gke r-revision --step reeval    # kept text towers: name-only AUC with and without those images
    python -m gke r-revision --step export    # ledger + per-concept tables + name sheet -> revision_results.zip

Each step skips work that is already in the store, so a rerun after a lost session continues.
"""
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gke import env, ledger
from gke.config import _wrap
from gke.eval.harness import NEAR_DUPS, evaluate, test_table
from gke.log import log
from gke.train.embed import load_emb

OUT = "analysis/revision"
THRESHOLDS = (0.90, 0.95, 0.98)


def dedup(cfg, store):
    if store.pull(NEAR_DUPS):
        log(f"[revision] {NEAR_DUPS} already in the store")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, _ = load_emb(store, "clip", "train")
    te, te_keys = load_emb(store, "clip", "test")
    _, tr_keys = load_emb(store, "clip", "train")
    A = torch.from_numpy(tr).to(dev).float()
    best, arg = [], []
    for a in range(0, len(te), 512):
        s = torch.from_numpy(te[a:a + 512]).to(dev).float() @ A.T
        m, i = s.max(1)
        best.append(m.cpu().numpy())
        arg.append(i.cpu().numpy())
    best, arg = np.concatenate(best), np.concatenate(arg)
    df = pd.DataFrame({"key": te_keys, "max_cos": best, "nn_train_key": [tr_keys[j] for j in arg]})
    df.to_parquet(store.path(NEAR_DUPS), index=False)
    summary = {f"n_test_ge_{t}": int((best >= t).sum()) for t in THRESHOLDS} | {
        "n_test": int(len(best)), "threshold_used": float(cfg.eval.get("dedup_threshold", 0.95)),
        "max_cos_quantiles": {q: float(np.quantile(best, q)) for q in (0.5, 0.9, 0.99, 0.999)}}
    store.path(f"{OUT}/near_dups_summary.json").write_text(json.dumps(summary, indent=2))
    store.commit(add=[NEAR_DUPS, f"{OUT}/near_dups_summary.json"])
    log(f"[revision] near duplicates: {summary}")


def _parse(rid):
    loop, gen, strategy, enc_init, seed, *tag = rid.split("__")
    enc, init = enc_init.split("-", 1)
    return enc, init


def reeval(cfg, store):
    """Name-only AUC of every kept text tower, with and without near-duplicate test images (no retraining)."""
    from gke.train.textenc import TextTower
    if not store.pull(NEAR_DUPS):
        raise SystemExit("run --step dedup first")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    towers = sorted(f for f in store.remote_files("runs/") if f.endswith("/text_tower.pt"))
    log(f"[revision] {len(towers)} kept text towers")
    for rel in towers:
        rid = rel.split("/")[1]
        out = f"runs/{rid}/per_concept_dedup.parquet"
        if store.exists(out):
            log(f"[revision] {rid}: already re-evaluated")
            continue
        enc, init = _parse(rid)
        c = _wrap(dict(cfg))
        c["train"] = dict(cfg.train, encoder=enc, text_init=init)
        c["eval"] = dict(cfg.eval, query_sets=["template"], benchmarks={}, min_concept_images=5)
        c = _wrap(c)
        emb, _ = load_emb(store, enc, "test")
        tower = TextTower(c, enc, init, emb.shape[1]).to(dev)
        p = store.pull(rel, required=True)
        tower.load_state_dict(torch.load(p, map_location=dev))
        tower.eval()
        with torch.no_grad():
            metrics, pc = evaluate(c, store, tower, enc, dev)
        pc.to_parquet(store.path(out), index=False)
        store.commit(add=[out])
        Path(p).unlink(missing_ok=True)  # 440 MB each: keep the session's disk free
        t = metrics["template"]
        log(f"[revision] {rid}: names AUC {t['entity']['AUC']:.4f} -> {t['entity'].get('AUC_dedup')} without "
            f"near duplicates; common nouns {t['common_noun']['AUC']:.4f} -> {t['common_noun'].get('AUC_dedup')}")
        del tower
        torch.cuda.empty_cache()


def untuned(cfg, store):
    """CLIP's pretrained text encoder with no fine-tuning at all: the baseline for the pretrained-text setup
    (style-free name-only AUC, query-style retrieval and the zero-shot benchmarks, Let-It-Wag included)."""
    from gke.train.textenc import TextTower
    out_pc, out_m = f"{OUT}/untuned_clip_per_concept.parquet", f"{OUT}/untuned_clip_metrics.json"
    if store.exists(out_m):
        log(f"[revision] {out_m} already in the store")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c = _wrap(dict(cfg))
    c["train"] = dict(cfg.train, encoder="clip", text_init="pretrained")
    c = _wrap(c)
    emb, _ = load_emb(store, "clip", "test")
    tower = TextTower(c, "clip", "pretrained", emb.shape[1]).to(dev).eval()
    with torch.no_grad():
        metrics, pc = evaluate(c, store, tower, "clip", dev)
    pc.to_parquet(store.path(out_pc), index=False)
    store.path(out_m).write_text(json.dumps(metrics, indent=2, default=float))
    store.commit(add=[out_pc, out_m])
    t, z = metrics["template"], metrics["zeroshot"]
    log(f"[revision] untuned CLIP text encoder: names AUC {t['entity']['AUC']:.4f}, common nouns "
        f"{t['common_noun']['AUC']:.4f}, Let-It-Wag top-1 {z.get('letitwag', {}).get('top1')}, "
        f"alt R@5 {metrics['alt']['all'].get('R@5')}")


def _name_sheet(cfg, store, df):
    """The style-free test's names with example alt-texts, for checking by hand that each is a real name."""
    r0 = df[(df["x.strategy"] == "R0") & (df["x.tag"] == "sty") & (df["x.text_init"] == "bert")
            & (df["x.encoder"] == "clip")]["run_id"]
    for rid in r0:
        p = store.pull(f"runs/{rid}/per_concept.parquet")
        if p:
            pc = pd.read_parquet(p)
            break
    else:
        return None
    names = pc[(pc["group"] == "ent")].sort_values("n_test", ascending=False)
    t, _ = test_table(cfg, store)
    rows = []
    for c, n in zip(names["concept"], names["n_test"]):
        e = c[2:]
        alts = t.loc[t["ents"].map(lambda es: e in es), "alt"].head(3).tolist()
        rows.append({"concept": e, "n_test_images": int(n), **{f"example_alt_{i + 1}": a for i, a in enumerate(alts)},
                     "is_real_name (y/n)": "", "type (place/org/brand/product/work/event/other)": "", "note": ""})
    return pd.DataFrame(rows)


def export(cfg, store):
    df = ledger.collect(store)
    sty = df[df.get("x.tag", pd.Series(dtype=str)).fillna("") == "sty"]
    root = Path("/kaggle/working" if env.on_kaggle() else store.root) / "revision_results"
    shutil.rmtree(root, ignore_errors=True)
    (root / "per_concept").mkdir(parents=True)
    sty.to_csv(root / "sty_runs.csv", index=False)
    df.to_csv(root / "all_results.csv", index=False)
    n = 0
    for rid in sty["run_id"]:
        for name in ("per_concept", "per_concept_dedup"):
            p = store.pull(f"runs/{rid}/{name}.parquet")
            if p:
                shutil.copy(p, root / "per_concept" / f"{rid}__{name}.parquet")
                n += 1
    for rel in (NEAR_DUPS, f"{OUT}/near_dups_summary.json", f"{OUT}/untuned_clip_per_concept.parquet",
                f"{OUT}/untuned_clip_metrics.json"):
        p = store.pull(rel)
        if p:
            shutil.copy(p, root / Path(rel).name)
    sheet = _name_sheet(cfg, store, sty)
    if sheet is not None:
        sheet.to_csv(root / "names_to_check.csv", index=False, encoding="utf-8-sig")
    z = root.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in root.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(root.parent))
    log(f"[revision] {len(sty)} style-check runs, {n} per-concept tables -> {z} "
        f"({z.stat().st_size / 1e6:.1f} MB): download it from the Output tab")


def run(cfg, store, step):
    for s in (["dedup", "reeval", "export"] if step == "all" else [step]):
        {"dedup": dedup, "reeval": reeval, "untuned": untuned, "export": export}[s](cfg, store)
