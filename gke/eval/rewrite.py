"""Member C, Q1: the AI-style query set. Each held-out alt-text is rewritten in AI-caption style by a
small instruction-tuned LLM (not one of our captioners), keeping its named entities. If a rewrite drops an
entity, the entities are appended so the query still asks for them.
Output: eval/queries/aistyle_test.parquet (key, query, kept_all_entities). Both GPUs, resumable in chunks.
"""
import pandas as pd
import torch

from gke import gpus
from gke.data.gen0 import load_meta
from gke.log import log
from gke.resume import Budget, Stage, atomic_write
from gke.text import concepts as C

REL = "eval/queries/aistyle"
PROMPT = ("Rewrite this web image description as a plain, factual AI-generated image caption: one sentence "
          "that describes what is visible. Keep these names exactly as written: {names}. "
          "Reply with the caption only.\n\nDescription: {alt}")
CHUNK = 500


def _rows(store):
    meta = load_meta(store, "test")[["key", "alt"]]
    con = C.load(store, "concepts")[["key", "ents_surface"]]
    return meta.merge(con, on="key")


def worker(cfg, store):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    w, n = gpus.worker_slice()
    stage = Stage(store, REL, Budget(cfg.budget.hours), margin_min=5, pull=False)
    rows = _rows(store)
    chunks = [f"c{i:05d}" for i in range(0, len(rows), CHUNK)][w::n]
    todo = stage.todo(chunks)
    if not todo:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.eval.rewrite_model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.eval.rewrite_model, dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval()
    bs = int(cfg.eval.rewrite_batch)
    for ch in todo:
        i0 = int(ch[1:])
        part = rows.iloc[i0:i0 + CHUNK]
        out = []
        for j in range(0, len(part), bs):
            b = part.iloc[j:j + bs]
            msgs = [[{"role": "user", "content": PROMPT.format(names=", ".join(e) or "none", alt=a)}]
                    for a, e in zip(b["alt"], b["ents_surface"])]
            text = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            x = tok(text, return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=60, do_sample=False)
            out += [s.strip().split("\n")[0] for s in tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]
        df = part[["key"]].copy()
        q, kept = [], []
        for s, ents in zip(out, part["ents_surface"]):
            miss = [e for e in ents if e.lower() not in s.lower()]
            q.append(s if not miss else s.rstrip(". ") + ". " + ", ".join(miss))
            kept.append(not miss)
        df["query"], df["kept_all_entities"] = q, kept
        atomic_write(stage.dir / f"part-{ch}.parquet", lambda t: df.to_parquet(t, index=False))
        stage.done(ch, {"n": len(df)})
        if stage.out_of_time():
            break


def run(cfg, store, child_args):
    final = REL + "_test.parquet"
    if store.pull("eval/queries/aistyle_test.parquet"):
        log("[c-rewrite] already done")
        return
    store.pull(REL)
    gpus.run_sharded(["_rewrite", *child_args], store, REL)
    rows = _rows(store)
    d = store.path(REL + "/_x").parent
    chunks = [f"c{i:05d}" for i in range(0, len(rows), CHUNK)]
    if not all((d / "_done" / f"{c}.json").exists() for c in chunks):
        log("[c-rewrite] not finished; rerun `c-rewrite`")
        return
    df = pd.concat([pd.read_parquet(d / f"part-{c}.parquet") for c in chunks], ignore_index=True)
    df.to_parquet(store.path("eval/queries/aistyle_test.parquet"), index=False)
    store.push("eval/queries/aistyle_test.parquet")
    log(f"[c-rewrite] {len(df)} queries; {df['kept_all_entities'].mean():.0%} kept every entity unaided")
