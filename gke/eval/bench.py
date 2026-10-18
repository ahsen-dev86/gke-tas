"""Member C: prepare external benchmarks once per image tower: download, embed images, store labels.

bench/<encoder>/<name>.npz  with emb (float16), labels or captions, and meta (classnames, templates).
Kinds: wds_cls / wds_ret (clip-benchmark WebDataset repos on Hugging Face), hf_cls (parquet with image+label).
Both GPUs: each benchmark is one job in the queue.
"""
import io
import json
import tarfile

import numpy as np
import torch
from PIL import Image

from gke import env
from gke.log import log


def _templates(name, repo_files_dir):
    from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES
    p = repo_files_dir / "zeroshot_classification_templates.txt"
    if p.exists():
        return [l.strip() for l in p.read_text().splitlines() if l.strip()]
    if name in ("imagenet1k", "letitwag"):
        return [t("{}") for t in OPENAI_IMAGENET_TEMPLATES]
    return ["a photo of a {}."]


def _wds_samples(repo, max_images):
    """Yield sample dicts (fields by extension) from a clip-benchmark WebDataset repo, shard by shard."""
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("test/") and f.endswith(".tar"))
    files = sorted(files, key=lambda f: int(f.split("/")[-1].split(".")[0]))
    n = 0
    for f in files:
        p = hf_hub_download(repo, f, repo_type="dataset", token=env.secret("HF_TOKEN"))
        cur, cur_key = {}, None
        with tarfile.open(p) as tf:
            for m in tf:
                if not m.isfile():
                    continue
                key, _, ext = m.name.partition(".")
                if key != cur_key and cur:
                    yield cur
                    n += 1
                    if n >= max_images:
                        return
                    cur = {}
                cur_key = key
                cur[ext] = tf.extractfile(m).read()
        if cur:
            yield cur
            n += 1
            if n >= max_images:
                return


def _image(sample):
    for ext in ("webp", "jpg", "png", "jpeg"):
        if ext in sample:
            return Image.open(io.BytesIO(sample[ext])).convert("RGB")
    raise KeyError("no image in sample")


def prepare(cfg, store, encoder, name):
    rel = f"bench/{encoder}/{name}.npz"
    if store.pull(rel):
        log(f"[c-bench] {rel} exists")
        return
    from huggingface_hub import hf_hub_download, snapshot_download
    from gke.train.embed import image_tower
    b = cfg.eval.benchmarks[name]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = image_tower(cfg, encoder)
    model = model.to(dev).half() if dev.type == "cuda" else model.to(dev)
    labels, captions, cap_img, embs, buf = [], [], [], [], []
    bs = int(cfg.embed.batch_size)
    count = [0]

    def add(im):  # embed in batches as images stream in (ImageNet does not fit in RAM)
        buf.append(preprocess(im))
        count[0] += 1
        if len(buf) >= bs:
            flush()

    def flush():
        if not buf:
            return
        with torch.no_grad():
            x = torch.stack(buf).to(dev, dtype=next(model.parameters()).dtype)
            embs.append(torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1).cpu().half().numpy())
        buf.clear()
    if b["kind"] in ("wds_cls", "wds_ret"):
        d = snapshot_download(b["repo"], repo_type="dataset", allow_patterns=["*.txt"], token=env.secret("HF_TOKEN"))
        from pathlib import Path
        d = Path(d)
        for i, s in enumerate(_wds_samples(b["repo"], int(b["max_images"]))):
            add(_image(s))
            if b["kind"] == "wds_cls":
                labels.append(int(s["cls"].decode().strip()))
            else:
                for c in s["txt"].decode().split("\n"):
                    if c.strip():
                        captions.append(c.strip())
                        cap_img.append(i)
        meta = {"kind": "cls" if b["kind"] == "wds_cls" else "ret"}
        if b["kind"] == "wds_cls":
            cn = d / "classnames.txt"
            if cn.exists():
                meta["classnames"] = [l.strip() for l in cn.read_text().splitlines() if l.strip()]
            else:
                from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES
                meta["classnames"] = list(IMAGENET_CLASSNAMES)
            meta["templates"] = _templates(name, d)
    elif b["kind"] == "hf_cls":
        import pandas as pd
        from huggingface_hub import HfApi
        files = sorted(f for f in HfApi().list_repo_files(b["repo"], repo_type="dataset") if f.endswith(".parquet"))
        readme = open(hf_hub_download(b["repo"], "README.md", repo_type="dataset"), encoding="utf-8").read()
        names = _classnames_from_readme(readme)
        for f in files:
            df = pd.read_parquet(hf_hub_download(b["repo"], f, repo_type="dataset"))
            for r in df.itertuples(index=False):
                add(Image.open(io.BytesIO(r.image["bytes"])).convert("RGB"))
                labels.append(int(r.label))
                if count[0] >= int(b["max_images"]):
                    break
            if count[0] >= int(b["max_images"]):
                break
        meta = {"kind": "cls", "classnames": names, "templates": _templates(name, __import__("pathlib").Path("."))}
    else:
        raise ValueError(b["kind"])
    flush()
    out = store.path(rel)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, emb=np.concatenate(embs), labels=np.array(labels, dtype=np.int64),
             captions=np.array(captions, dtype=object), cap_img=np.array(cap_img, dtype=np.int64),
             meta=json.dumps(meta))
    tmp.replace(out)
    store.push(rel)
    log(f"[c-bench] {name}/{encoder}: {count[0]} images embedded")


def _classnames_from_readme(readme: str):
    import re
    names = {}
    for m in re.finditer(r"'(\d+)': (.+)", readme):
        names[int(m.group(1))] = m.group(2).strip().strip("'\"").replace("_", " ")
    return [names[i] for i in sorted(names)]
