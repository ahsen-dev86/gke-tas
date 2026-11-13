"""Member A: the web loop. A captioner learns from alt-text, then rewrites every training caption
and learns from its own output, generation after generation.

Steps of loop L (each resumable, each skipped once complete):
  train 0      fine-tune the pretrained captioner on Gen-0 alt-text -> captioners/L/gen0
  plain k      captioner gen k-1 writes a caption for every training image -> captions/L/gen{k}/plain.parquet
  anchored k   same captioner, forced to start with the alt-text anchors -> captions/L/gen{k}/anchored.parquet
  train k      captioner gen k-1 fine-tuned on plain k (k < last) -> captioners/L/gen{k}

`python -m gke a-loop` runs as many steps as fit in the session and stops cleanly; run it again to continue.
Caption passes use both GPUs (each takes half the shards). Fine-tuning uses both GPUs with DDP.
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from gke import gpus
from gke.data.gen0 import ImageDataset, collate_keep, load_meta, shards_dir
from gke.log import log
from gke.resume import Budget, Checkpointer, Stage, atomic_write, write_json
from gke.text import concepts as C


def cap_rel(loop, gen, mode):
    return f"captions/{loop}/gen{gen}/{mode}"


def model_rel(loop, gen):
    return f"captioners/{loop}/gen{gen}"


LOSS_VERSION = 2  # 2 = Florence-2 loss with a single label shift (see caption/models.py Florence.loss)


def complete(store, rel) -> bool:
    return store.exists(f"{rel}/_COMPLETE")


def discard_stale(cfg, store, loop):
    """A captioner fine-tuned with the old, double-shifted Florence loss writes garbled captions. If generation 0
    of this loop was made that way, delete the loop's captioners and captions so they are rebuilt."""
    if cfg.caption.family != "florence":
        return
    p = store.pull(f"{model_rel(loop, 0)}/_COMPLETE")
    if not p:
        return
    import json
    done = json.loads(p.read_text())
    frac = float(cfg.caption.gen0.alt_fraction)
    if done.get("loss_version") != LOSS_VERSION:
        why = "were fine-tuned with the old Florence loss"
    elif float(done.get("alt_fraction", 1.0)) != frac:
        why = f"were trained with caption.gen0.alt_fraction={done.get('alt_fraction', 1.0)} (now {frac})"
    else:
        return
    log(f"[a-loop] {loop}: captioners {why}; deleting them and their captions")
    for rel in (f"captioners/{loop}", f"captions/{loop}"):
        if store.exists(rel):
            store.delete(rel)


def train_rows(cfg, store) -> pd.DataFrame:
    rows = load_meta(store, "train")
    n = cfg.caption.image_subset
    if n and n < len(rows):  # fixed subset (seed 0) so every loop on a subset uses the same images
        rows = rows.sample(n=int(n), random_state=0).sort_values(["shard", "offset"])
    return rows.reset_index(drop=True)


def _rows_for(cfg, store, loop, gen, mode):
    if mode == "check":
        return load_meta(store, "test").head(int(os.environ.get("GKE_CHECK_N", 2000)))
    rows = train_rows(cfg, store)
    if mode == "anchored":
        anc = C.load(store, "anchors")
        rows = rows.merge(anc[["key", "prefix"]], on="key")
        rows = rows[rows["prefix"] != ""]
    return rows.reset_index(drop=True)


def _weights_for(store, loop, gen, mode, pull=True):
    """The captioner a step needs. Workers pass pull=False: the parent already pulled it, and two
    processes copying the same 0.5 GB file at once collide."""
    if mode == "base":
        return None
    src = model_rel(loop, gen if mode == "check" else gen - 1)
    p = store.pull(src, required=True) if pull else store.root / src
    if not (p / "_COMPLETE").exists():
        raise RuntimeError(f"{src} is not finished yet")
    return p


# ---------------- worker processes ----------------

def caption_worker(cfg, store, loop, gen, mode):
    """Runs inside one GPU worker: captions this worker's share of the shards."""
    w, n = gpus.worker_slice()
    rel = cap_rel(loop, gen, mode)
    stage = Stage(store, rel, Budget(cfg.budget.hours), margin_min=10, pull=False)
    rows = _rows_for(cfg, store, loop, gen, mode)
    shards = sorted(rows["shard"].unique())[w::n]
    todo = stage.todo(shards)
    if not todo:
        return
    from gke.caption.models import load_captioner
    cap = load_captioner(cfg, _weights_for(store, loop, gen, mode, pull=False))
    sdir = shards_dir(cfg)
    bs = int(cfg.caption.batch_size)
    for shard in todo:
        part = rows[rows["shard"] == shard]
        dl = torch.utils.data.DataLoader(ImageDataset(part, sdir), batch_size=bs, num_workers=2,
                                         collate_fn=collate_keep)
        pre = dict(zip(part["key"], part["prefix"])) if mode == "anchored" else None
        keys, caps, t0 = [], [], time.time()
        for kb, imgs in dl:
            caps += cap.caption(imgs, [pre[k] for k in kb] if pre else None)
            keys += kb
        df = pd.DataFrame({"key": keys, "caption": caps})
        if pre:
            df["prefix"] = [pre[k] for k in keys]
        atomic_write(stage.dir / f"part-{shard}.parquet", lambda t: df.to_parquet(t, index=False))
        stage.done(shard, {"n": len(df), "sec": round(time.time() - t0, 1)})
        log(f"[{rel}] {shard}: {len(df)} captions, {len(df) / (time.time() - t0):.1f} img/s")
        if stage.out_of_time():
            break


def finetune_worker(cfg, store, loop, gen, max_steps=None):
    """One DDP rank. Fine-tunes captioner gen-1 (or the pretrained one for gen 0) into captioner gen."""
    import torch.distributed as dist
    from gke.caption.models import load_captioner
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                                init_method=os.environ.get("GKE_DDP_INIT", "env://"), rank=rank, world_size=world)
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
    ft = cfg.caption.finetune
    budget = Budget(cfg.budget.hours)

    rows = train_rows(cfg, store)
    if gen == 0:
        tgt = rows[["key", "alt"]].rename(columns={"alt": "target"})
        frac = float(cfg.caption.gen0.alt_fraction)
        if frac < 1.0:  # calibration knob: part of the targets are the base model's own captions
            base = pd.read_parquet(store.pull(cap_rel(loop, 0, "base") + ".parquet", required=True))
            tgt = tgt.merge(base.rename(columns={"caption": "basecap"}), on="key")
            use_base = np.random.default_rng(cfg.seed).random(len(tgt)) >= frac
            tgt.loc[use_base, "target"] = tgt.loc[use_base, "basecap"]
    else:
        tgt = pd.read_parquet(store.pull(cap_rel(loop, gen, "plain") + ".parquet", required=True))
        tgt = tgt.rename(columns={"caption": "target"})
    rows = rows.merge(tgt[["key", "target"]], on="key")
    if ft.subset and ft.subset < len(rows):
        rows = rows.sample(n=int(ft.subset), random_state=int(cfg.caption.loop_seed) * 1000 + gen)
    order = np.random.default_rng(int(cfg.caption.loop_seed) * 1000 + gen).permutation(len(rows))
    mine = rows.iloc[order[rank::world]].reset_index(drop=True)

    prev = None if gen == 0 else _weights_for(store, loop, gen, "plain", pull=False)
    cap = load_captioner(cfg, prev, train=True, device=dev)
    model = cap.model
    params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
        cap.model = model.module  # loss() calls go through .module; gradients still sync via the DDP hooks below
    opt = torch.optim.AdamW(params, lr=float(ft.lr), weight_decay=float(ft.weight_decay))
    bs, acc = int(ft.batch_size), int(ft.grad_accum)
    total = max(1, int(ft.epochs) * len(mine) // (bs * acc))
    if max_steps:
        total = min(total, int(max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(ft.warmup))) * max(0.0, 1 - s / total))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ck = Checkpointer(store, f"{model_rel(loop, gen)}_train/ckpt.pt", ft.ckpt_every_min)
    step = 0
    state = ck.load()
    if state:
        named = dict(model.named_parameters()) if world == 1 else dict(model.module.named_parameters())
        for k, v in state["params"].items():
            named[k].data.copy_(v.float())
        sched.load_state_dict(state["sched"])
        step = state["step"]

    def save_ckpt(force=False):
        if rank != 0:
            return
        net = model.module if world > 1 else model
        # trainable weights in fp16, no optimizer state: ~0.3 GB instead of ~2.7 GB. On resume Adam restarts
        # its moment estimates, which is harmless at fine-tuning learning rates.
        ck.save({"step": step, "sched": sched.state_dict(),
                 "params": {k: v.detach().cpu().half() for k, v in net.named_parameters() if v.requires_grad}}, force)

    start = step * bs * acc
    dl = torch.utils.data.DataLoader(_TargetDataset(mine.iloc[start:], shards_dir(cfg)), batch_size=bs,
                                     num_workers=2, collate_fn=_collate_targets, drop_last=True)
    log(f"[finetune {loop} gen{gen}] rank {rank}/{world}: steps {step}->{total}, {len(mine)} images/rank")
    it, t0 = iter(dl), time.time()
    while step < total:
        for a in range(acc):
            try:
                imgs, texts = next(it)
            except StopIteration:
                step = total
                break
            sync = world > 1 and a < acc - 1
            ctx = model.no_sync() if sync else _null()
            with ctx, torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out_loss = _ddp_loss(model, cap, imgs, texts, world) / acc
            scaler.scale(out_loss).backward()
        if step >= total:
            break
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if step % 20 == 0 or step == 1:
            log(f"[finetune {loop} gen{gen}] step {step}/{total} loss {out_loss.item() * acc:.3f} "
                f"({(time.time() - t0) / step:.2f}s/step this session)")
        save_ckpt()
        if _stop_all(budget.expired(15), world):
            save_ckpt(force=True)
            log(f"[finetune {loop} gen{gen}] out of time at step {step}; rerun to continue")
            break
    if step >= total and rank == 0:
        out = store.path(model_rel(loop, gen) + "/_x").parent
        cap.model.half()  # final weights in fp16: half the disk, same captions
        cap.save(out)
        write_json(out / "_COMPLETE", {"steps": total, "images": len(rows), "seconds": time.time() - t0,
                                         "loss_version": LOSS_VERSION,
                                         "alt_fraction": float(cfg.caption.gen0.alt_fraction)})
        log(f"[finetune {loop} gen{gen}] done -> {model_rel(loop, gen)}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def _ddp_loss(model, cap, imgs, texts, world):
    if world == 1:
        return cap.loss(imgs, texts)
    # route the forward through the DDP wrapper so gradients are averaged across GPUs
    real = cap.model
    cap.model = model
    try:
        return cap.loss(imgs, texts)
    finally:
        cap.model = real


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _stop_all(flag, world):
    if world == 1:
        return flag
    import torch.distributed as dist
    t = torch.tensor([1.0 if flag else 0.0], device="cuda" if torch.cuda.is_available() else "cpu")
    dist.all_reduce(t)
    return t.item() > 0


class _TargetDataset(ImageDataset):
    def __init__(self, rows, sdir):
        super().__init__(rows, sdir)
        self.targets = rows["target"].tolist()

    def __getitem__(self, i):
        _, img = super().__getitem__(i)
        return img, self.targets[i]


def _collate_targets(batch):
    imgs, texts = zip(*batch)
    return list(imgs), list(texts)


# ---------------- orchestration (parent process) ----------------

def merge(store, rel):
    d = store.path(rel + "/_x").parent
    parts = sorted(d.glob("part-*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()
    atomic_write(store.path(rel + ".parquet"), lambda t: df.to_parquet(t, index=False))
    write_json(d / "_COMPLETE", {"n": len(df)})
    store.push(rel + ".parquet")
    store.push(rel)
    log(f"[{rel}] complete: {len(df)} captions")
    return df


def run_caption_pass(cfg, store, loop, gen, mode, child_args):
    rel = cap_rel(loop, gen, mode)
    if complete(store, rel):
        return True
    store.pull(rel)
    _weights_for(store, loop, gen, mode)  # pull the captioner once, before the workers start
    gpus.run_sharded(["_caption", "--loop", loop, "--gen", str(gen), "--mode", mode, *child_args], store, rel)
    rows = _rows_for(cfg, store, loop, gen, mode)
    stage = Stage(store, rel, Budget(cfg.budget.hours), pull=False)
    if all(stage.is_done(s) for s in rows["shard"].unique()):
        merge(store, rel)
        return True
    return False


def run_finetune(cfg, store, loop, gen, child_args, max_steps=None):
    rel = model_rel(loop, gen)
    if complete(store, rel):
        return True
    store.pull(f"{rel}_train")
    if gen > 0:
        store.pull(cap_rel(loop, gen, "plain") + ".parquet", required=True)
        _weights_for(store, loop, gen, "plain")
    extra = ["--max-steps", str(max_steps)] if max_steps else []
    gpus.run_ddp(["_finetune", "--loop", loop, "--gen", str(gen), *extra, *child_args], store, f"{rel}_train")
    store.push(rel)
    if complete(store, rel):
        store.delete(f"{rel}_train")  # the resume checkpoint is no longer needed
        return True
    return False


def run_loop(cfg, store, child_args):
    budget = Budget(cfg.budget.hours)
    loop, K = cfg.caption.loop_name, int(cfg.caption.n_generations)
    discard_stale(cfg, store, loop)
    steps = []
    if float(cfg.caption.gen0.alt_fraction) < 1.0:
        steps.append(("base", 0))
    steps.append(("train", 0))
    for k in range(1, K + 1):
        steps += [("plain", k), ("anchored", k)] + ([("train", k)] if k < K else [])
    for kind, k in steps:
        if budget.expired(30):
            log("[a-loop] less than 30 minutes left: stopping here. Rerun `a-loop` in a new session.")
            return False
        log(f"[a-loop] step {kind} gen{k}")
        ok = (run_finetune(cfg, store, loop, k, child_args) if kind == "train"
              else run_caption_pass(cfg, store, loop, k, kind, child_args))
        if not ok:
            log(f"[a-loop] step {kind} gen{k} not finished in this session. Rerun `a-loop` to continue.")
            return False
        _prune_captioners(cfg, store, loop, k if kind == "train" else None)
    log(f"[a-loop] loop {loop} complete: {K} generations")
    return True


def _prune_captioners(cfg, store, loop, gen):
    """Delete captioner generations that are no longer needed (keep caption.keep_captioner_gens and the
    newest one, which writes the next generation). Saves ~0.5 GB per generation locally and remotely."""
    if gen is None:
        return
    keep = set(cfg.caption.keep_captioner_gens) | {gen}
    for g in range(gen):
        if g not in keep and store.exists(f"{model_rel(loop, g)}/_COMPLETE"):
            store.delete(model_rel(loop, g))
