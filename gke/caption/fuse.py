"""R13, the fusion baseline (VeCLIP / LaCLIP style): a small instruction-tuned LLM merges each image's original
web description with its AI caption into one caption. It is the existing way to "keep" original information
that our intervention (anchoring + retention) has to beat.

    b-fuse --loop llava              fuse alt-text with Recap-DataComp-1B's LLaMA-3 captions (needs only the
                                     candidates file, so it can run before any image is downloaded)
    b-fuse --loop florence_main      fuse alt-text with our captioner's generation-k plain captions

Output: captions/<loop>/gen<k>/fused.parquet (key, caption). Both GPUs, resumable in chunks.
"""
import pandas as pd
import torch

from gke import gpus
from gke.log import log
from gke.resume import Budget, Stage, atomic_write

PROMPT = ("Two descriptions of the same image are given. Merge them into one image caption of one or two "
          "sentences. Describe what is visible as the AI caption does, and keep the specific facts from the web "
          "description: names of places, brands, products, titles and dates. Do not add anything that is in "
          "neither description. Reply with the caption only.\n\nWeb description: {alt}\nAI caption: {cap}")
CHUNK = 500


def _rel(loop, gen):
    return f"captions/{loop}/gen{gen}/fused"


def _rows(cfg, store, loop, gen):
    """key, alt, cap in a fixed order (every worker must see the same list)."""
    if loop == "llava":
        from gke.data.gen0 import CANDIDATES
        df = pd.read_parquet(store.pull(CANDIDATES, required=True), columns=["key", "alt", "llava"])
        return df.rename(columns={"llava": "cap"}).dropna().sort_values("key").reset_index(drop=True)
    from gke.data.gen0 import load_meta
    meta = load_meta(store, "train")[["key", "alt"]]
    cap = pd.read_parquet(store.pull(f"captions/{loop}/gen{gen}/plain.parquet", required=True))[["key", "caption"]]
    df = meta.merge(cap.rename(columns={"caption": "cap"}), on="key").dropna()
    return df.sort_values("key").reset_index(drop=True)


def _chunks(n):
    return [f"c{i:07d}" for i in range(0, n, CHUNK)]


def worker(cfg, store, loop, gen):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    w, n = gpus.worker_slice()
    rel = _rel(loop, gen)
    stage = Stage(store, rel, Budget(cfg.budget.hours), margin_min=5, pull=False)
    rows = _rows(cfg, store, loop, gen)
    todo = stage.todo(_chunks(len(rows))[w::n])
    if not todo:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = cfg.caption.fuse_model
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float16 if dev.type == "cuda" else torch.float32).to(dev).eval()
    bs = int(cfg.caption.fuse_batch)
    for ch in todo:
        i0 = int(ch[1:])
        part = rows.iloc[i0:i0 + CHUNK]
        out = []
        for j in range(0, len(part), bs):
            b = part.iloc[j:j + bs]
            msgs = [[{"role": "user", "content": PROMPT.format(alt=a, cap=c)}] for a, c in zip(b["alt"], b["cap"])]
            text = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            x = tok(text, return_tensors="pt", padding=True, truncation=True, max_length=384).to(dev)
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=72, do_sample=False)
            dec = tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
            out += [s.strip().split("\n")[0].strip() for s in dec]
        df = pd.DataFrame({"key": part["key"].to_numpy(), "caption": out})
        df.loc[df["caption"] == "", "caption"] = part["cap"].to_numpy()[(df["caption"] == "").to_numpy()]
        atomic_write(stage.dir / f"part-{ch}.parquet", lambda t: df.to_parquet(t, index=False))
        stage.done(ch, {"n": len(df)})
        if stage.out_of_time():
            break


def run(cfg, store, loop, gen, child_args):
    rel = _rel(loop, gen)
    if store.pull(rel + ".parquet"):
        log(f"[b-fuse] {rel}.parquet already exists")
        return True
    store.pull(rel)
    gpus.run_sharded(["_fuse", "--loop", loop, "--gen", str(gen), *child_args], store, rel)
    rows = _rows(cfg, store, loop, gen)
    d = store.path(rel + "/_x").parent
    chunks = _chunks(len(rows))
    left = [c for c in chunks if not (d / "_done" / f"{c}.json").exists()]
    if left:
        log(f"[b-fuse] {len(left)} of {len(chunks)} chunks left; rerun `b-fuse --loop {loop}`")
        return False
    df = pd.concat([pd.read_parquet(d / f"part-{c}.parquet") for c in chunks], ignore_index=True)
    atomic_write(store.path(rel + ".parquet"), lambda t: df.to_parquet(t, index=False))
    store.push(rel + ".parquet")
    store.delete(rel)  # the chunk parts are merged; free the space
    log(f"[b-fuse] {rel}: {len(df)} fused captions")
    return True
