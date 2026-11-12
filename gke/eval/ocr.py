"""Member C: the text-in-image test slice. EasyOCR over the held-out images only.
Output: data/gen0/ocr_test.parquet (key, ocr_words, ocr_text). Images with >= 3 words form the slice.
"""
import numpy as np
import pandas as pd

from gke import gpus
from gke.data.gen0 import ImageReader, load_meta, shards_dir
from gke.log import log
from gke.resume import Budget, Stage, atomic_write

REL = "data/gen0/ocr"


def worker(cfg, store):
    import easyocr
    import torch
    w, n = gpus.worker_slice()
    stage = Stage(store, REL, Budget(cfg.budget.hours), margin_min=5, pull=False)
    meta = load_meta(store, "test")
    shards = sorted(meta["shard"].unique())[w::n]
    todo = stage.todo(shards)
    if not todo:
        return
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
    img = ImageReader(shards_dir(cfg))
    for s in todo:
        part = meta[meta["shard"] == s]
        rows = []
        for r in part.itertuples(index=False):
            res = reader.readtext(np.array(img(r.shard, r.offset, r.size, r.key)), detail=0)
            words = " ".join(res).split()
            rows.append({"key": r.key, "ocr_words": len(words), "ocr_text": " ".join(words)[:300]})
        df = pd.DataFrame(rows)
        atomic_write(stage.dir / f"part-{s}.parquet", lambda t: df.to_parquet(t, index=False))
        stage.done(s, {"n": len(df)})
        if stage.out_of_time():
            break


def run(cfg, store, child_args):
    if store.pull("data/gen0/ocr_test.parquet"):
        log("[c-ocr] already done")
        return
    store.pull(REL)
    gpus.run_sharded(["_ocr", *child_args], store, REL)
    meta = load_meta(store, "test")
    d = store.path(REL + "/_x").parent
    shards = sorted(meta["shard"].unique())
    if not all((d / "_done" / f"{s}.json").exists() for s in shards):
        log("[c-ocr] not finished; rerun `c-ocr`")
        return
    df = pd.concat([pd.read_parquet(d / f"part-{s}.parquet") for s in shards], ignore_index=True)
    df.to_parquet(store.path("data/gen0/ocr_test.parquet"), index=False)
    store.push("data/gen0/ocr_test.parquet")
    log(f"[c-ocr] {len(df)} test images; {(df['ocr_words'] >= 3).mean():.1%} contain >= 3 words")
