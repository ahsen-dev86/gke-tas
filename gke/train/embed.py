"""Member B, step B1: cache frozen image embeddings once per image tower (LiT setup).

emb/<encoder>/train.npy, test.npy  (float16, L2-normalised, rows in meta order)
emb/<encoder>/train_keys.parquet, test_keys.parquet
Both GPUs: each worker embeds half of the shards.
"""
import numpy as np
import pandas as pd
import torch

from gke import gpus
from gke.data.gen0 import ImageDataset, load_meta, shards_dir
from gke.log import log
from gke.resume import Budget, Stage, atomic_write, write_json


def image_tower(cfg, encoder):
    import open_clip
    e = cfg.embed.encoders[encoder]
    model, _, preprocess = open_clip.create_model_and_transforms(e["arch"], pretrained=e["pretrained"])
    model.eval()
    return model, preprocess


def _rel(encoder):
    return f"emb/{encoder}"


def embed_worker(cfg, store, encoder):
    w, n = gpus.worker_slice()
    rel = _rel(encoder) + "/parts"
    stage = Stage(store, rel, Budget(cfg.budget.hours), margin_min=5, pull=False)
    meta = load_meta(store, ["train", "test"])
    shards = sorted(meta["shard"].unique())[w::n]
    todo = stage.todo(shards)
    if not todo:
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = image_tower(cfg, encoder)
    model = model.to(dev).half() if dev.type == "cuda" else model.to(dev)
    sdir = shards_dir(cfg)
    for shard in todo:
        part = meta[meta["shard"] == shard]
        ds = _Prep(ImageDataset(part, sdir), preprocess)
        dl = torch.utils.data.DataLoader(ds, batch_size=int(cfg.embed.batch_size), num_workers=2)
        keys, embs = [], []
        with torch.no_grad():
            for kb, x in dl:
                x = x.to(dev, dtype=next(model.parameters()).dtype)
                f = model.encode_image(x)
                embs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().half().numpy())
                keys += list(kb)
        np.save(stage.dir / f"part-{shard}.npy", np.concatenate(embs))
        atomic_write(stage.dir / f"part-{shard}.parquet",
                     lambda t: pd.DataFrame({"key": keys}).to_parquet(t, index=False))
        stage.done(shard, {"n": len(keys)})
        if stage.out_of_time():
            break


class _Prep(torch.utils.data.Dataset):
    def __init__(self, base, preprocess):
        self.base, self.pre = base, preprocess

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        k, img = self.base[i]
        return k, self.pre(img)


def ensure_arch(cfg, store, encoder):
    """Caches made with a different model (arch or weights) are wrong, not just old: delete them.
    Each cache folder carries ARCH.txt; a folder without it predates this check and is treated as stale.
    Call only from a parent process (workers cannot delete)."""
    e = cfg.embed.encoders[encoder]
    tag = f"{e['arch']}|{e['pretrained']}"
    for rel in (_rel(encoder), f"bench/{encoder}"):
        mark = f"{rel}/ARCH.txt"
        p = store.pull(mark)
        if p and p.read_text().strip() == tag:
            continue
        if store.exists(rel):
            log(f"[cache] {rel} was made with another model (now {tag}): deleting it so it is rebuilt")
            store.delete(rel)
        store.path(mark).write_text(tag)
        store.push(mark)


def run_embed(cfg, store, encoder, child_args):
    ensure_arch(cfg, store, encoder)
    final = _rel(encoder) + "/test.npy"
    if store.pull(final) and store.pull(_rel(encoder) + "/train.npy"):
        log(f"[b-embed] {encoder} embeddings already cached")
        return
    rel = _rel(encoder) + "/parts"
    store.pull(rel)
    gpus.run_sharded(["_embed", "--encoder", encoder, *child_args], store, rel)
    meta = load_meta(store, ["train", "test"])
    d = store.path(rel + "/_x").parent
    shards = sorted(meta["shard"].unique())
    missing = [s for s in shards if not (d / "_done" / f"{s}.json").exists()]
    if missing:
        log(f"[b-embed] {len(missing)} shards left; rerun `b-embed --encoder {encoder}`")
        return
    keys = pd.concat([pd.read_parquet(d / f"part-{s}.parquet") for s in shards], ignore_index=True)
    emb = np.concatenate([np.load(d / f"part-{s}.npy") for s in shards])
    pos = dict(zip(keys["key"], range(len(keys))))
    for split in ("train", "test"):
        m = meta[meta["split"] == split]
        idx = np.array([pos[k] for k in m["key"]])
        np.save(store.path(f"{_rel(encoder)}/{split}.npy"), emb[idx])
        m[["key"]].to_parquet(store.path(f"{_rel(encoder)}/{split}_keys.parquet"), index=False)
    write_json(store.path(f"{_rel(encoder)}/info.json"), {"dim": int(emb.shape[1]), "n": int(len(emb)),
                                                           **cfg.embed.encoders[encoder]})
    for f in ("train.npy", "test.npy", "train_keys.parquet", "test_keys.parquet", "info.json"):
        store.push(f"{_rel(encoder)}/{f}")
    log(f"[b-embed] {encoder}: {emb.shape} cached")


def load_emb(store, encoder, split):
    e = np.load(store.pull(f"{_rel(encoder)}/{split}.npy", required=True))
    k = pd.read_parquet(store.pull(f"{_rel(encoder)}/{split}_keys.parquet", required=True))["key"].tolist()
    return e, k
