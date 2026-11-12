"""Member B: train a text encoder against frozen, cached image embeddings (LiT), then evaluate.

Text tower options (train.text_init):
  pretrained  CLIP's (or SigLIP's) own text tower and weights
  bert        BERT trained on text only (no image grounding) + a linear projection
  scratch     CLIP's text-tower architecture, random weights
Loss: softmax contrastive for clip, sigmoid for siglip. One run = one (loop, gen, strategy, tower, seed).
Resumable: checkpoint every train.ckpt_every_min; a finished run is skipped (it is in the ledger).
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gke import ledger
from gke.log import log
from gke.resume import Budget, Checkpointer


class TextTower(nn.Module):
    def __init__(self, cfg, encoder, init, dim):
        super().__init__()
        self.kind = "bert" if init == "bert" else "clip"
        self.sigmoid = encoder == "siglip"
        if self.kind == "bert":
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(cfg.train.bert_id)
            self.net = AutoModel.from_pretrained(cfg.train.bert_id)
            # BERT-base at batch 512 x 77 tokens does not fit a 15 GB T4 without recomputing activations
            self.net.gradient_checkpointing_enable()
            self.proj = nn.Linear(self.net.config.hidden_size, dim)
            self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0 if self.sigmoid else 1 / 0.07)))
            self.logit_bias = nn.Parameter(torch.tensor(-10.0)) if self.sigmoid else None
        else:
            import open_clip
            e = cfg.embed.encoders[encoder]
            m = open_clip.create_model(e["arch"], pretrained=e["pretrained"] if init == "pretrained" else None)
            m.visual = None  # frozen image side is cached; drop it
            self.net = m
            self.tok = open_clip.get_tokenizer(e["arch"])
            self.logit_scale = m.logit_scale
            self.logit_bias = getattr(m, "logit_bias", None)
            if init == "scratch":
                with torch.no_grad():
                    self.logit_scale.fill_(math.log(10.0 if self.sigmoid else 1 / 0.07))
                    if self.logit_bias is not None:
                        self.logit_bias.fill_(-10.0)

    def forward(self, texts, device):
        if self.kind == "bert":
            x = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            h = self.net(**x).last_hidden_state
            mask = x["attention_mask"].unsqueeze(-1).float()
            f = self.proj((h * mask).sum(1) / mask.sum(1))
        else:
            f = self.net.encode_text(self.tok(texts).to(device))
        return F.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def encode(self, texts, device, bs=512):
        self.eval()
        out = []
        for i in range(0, len(texts), bs):
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out.append(self.forward(texts[i:i + bs], device).float())
        return torch.cat(out) if out else torch.zeros(0)


def contrastive_loss(t, v, tower):
    scale = tower.logit_scale.exp().clamp(max=100)
    logits = scale * t @ v.T
    if tower.sigmoid:
        logits = logits + tower.logit_bias
        labels = 2 * torch.eye(len(t), device=t.device) - 1
        return -F.logsigmoid(labels * logits).sum() / len(t)
    y = torch.arange(len(t), device=t.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2


def run_id(cfg, loop, gen, strategy, seed, tag=""):
    t = cfg.train
    rid = f"{loop}__g{gen}__{strategy}__{t.encoder}-{t.text_init}__s{seed}"
    return rid + (f"__{tag}" if tag else "")


def train_one(cfg, store, loop, gen, strategy, seed=0, tag=""):
    from gke.eval.harness import evaluate
    from gke.train.embed import load_emb
    from gke.train.strategies import build
    rid = run_id(cfg, loop, gen, strategy, seed, tag)
    if ledger.has(store, rid):
        log(f"[train] {rid} already done")
        return
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    caps, info = build(cfg, store, loop, gen, strategy, seed)
    emb, keys = load_emb(store, cfg.train.encoder, "train")
    pos = {k: i for i, k in enumerate(keys)}
    caps = caps[caps["key"].isin(pos)].reset_index(drop=True)
    img_idx = torch.tensor([pos[k] for k in caps["key"]])
    V = torch.from_numpy(emb).to(dev)
    texts = caps["caption"].tolist()

    tower = TextTower(cfg, cfg.train.encoder, cfg.train.text_init, emb.shape[1]).to(dev)
    t = cfg.train
    lr = float(t.lr if t.text_init == "pretrained" else t.lr_scratch)
    params = [p for p in tower.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=float(t.weight_decay))
    steps, bs = int(t.steps), int(t.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(t.warmup))) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ck = Checkpointer(store, f"runs/{rid}/ckpt.pt", t.ckpt_every_min)
    step, budget = 0, Budget(cfg.budget.hours)
    st = ck.load()
    if st:
        tower.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step = st["step"]
    g = torch.Generator().manual_seed(seed * 1000 + step)
    log(f"[train] {rid}: {len(caps)} pairs, steps {step}->{steps}, {info.get('alt_words_per_image', 0):.2f} alt words/img")
    t0 = time.time()
    tower.train()
    while step < steps:
        b = torch.randint(0, len(caps), (min(bs, len(caps)),), generator=g)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            tf = tower([texts[i] for i in b.tolist()], dev)
            loss = contrastive_loss(tf, V[img_idx[b].to(dev)].float(), tower)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step % 100 == 0 or step == 1:
            log(f"[train] {rid} step {step}/{steps} loss {loss.item():.3f}")
        state = lambda: {"step": step, "model": tower.state_dict(), "opt": opt.state_dict(),
                         "sched": sched.state_dict(), "scaler": scaler.state_dict()}
        if ck.every and time.time() - ck.last >= ck.every:
            ck.save(state(), force=True)
        if os.environ.get("GKE_CRASH_AT_STEP") and step == int(os.environ["GKE_CRASH_AT_STEP"]):
            ck.save(state(), force=True)  # smoke test only: checkpoint, then die like a lost session
            log(f"[train] simulated crash at step {step}")
            os._exit(1)
        if budget.expired(10):
            ck.save(state(), force=True)
            log(f"[train] {rid}: out of time at step {step}; rerun to continue")
            return
    train_min = (time.time() - t0) / 60
    metrics, per_concept = evaluate(cfg, store, tower, cfg.train.encoder, dev)
    pc_rel = f"runs/{rid}/per_concept.parquet"
    per_concept.to_parquet(store.path(pc_rel), index=False)
    adds = [pc_rel]
    if t.keep_ckpt:
        torch.save(tower.state_dict(), store.path(f"runs/{rid}/text_tower.pt"))
        adds.append(f"runs/{rid}/text_tower.pt")
    lrel = ledger.record(store, cfg, rid, "train", metrics,
                         {"loop": loop, "gen": gen, "strategy": strategy, "encoder": t.encoder, "text_init": t.text_init,
                          "seed": seed, "tag": tag, "train_minutes": round(train_min, 1), **info}, push=False)
    # one commit: results in, resume checkpoint out
    store.commit(add=adds + [lrel], delete=[f"runs/{rid}/ckpt.pt"])
