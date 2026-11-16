"""Member A, step A1: Generation 0 = DataComp images with their original alt-text.

a-urls      pick candidate rows from Recap-DataComp-1B (url, org_caption=alt-text, re_caption=LLaVA recaption)
a-download  download the images with img2dataset into WebDataset tar shards (CPU session, no GPU quota)
a-index     find every downloaded image inside its shard, split train/test, write data/gen0/meta.parquet

meta.parquet is the contract every other step reads (docs/DATA_CONTRACTS.md):
    key, url, domain, alt, llava, shard, offset, size, split (train | test | spare)
"""
import html
import io
import json
import os
import re
import tarfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from gke import env
from gke.log import log

CANDIDATES = "data/gen0/candidates.parquet"
META = "data/gen0/meta.parquet"

_FILE_RE = re.compile(r"(?:\.(?:jpe?g|png|gif|webp|bmp)\b)|^(?:img|dsc|image)[_\-]?\d+", re.I)
_URL_RE = re.compile(r"https?://|www\.", re.I)


def _english_like(s: str) -> bool:
    if not s:
        return False
    ascii_share = sum(c.isascii() for c in s) / len(s)
    letters = sum(c.isalpha() for c in s)
    return ascii_share > 0.97 and letters / max(1, len(s)) > 0.6


def _domain(url: str) -> str:
    try:
        d = urlparse(url).netloc.lower()
        return d[4:] if d.startswith("www.") else d
    except Exception:
        return ""


def build_candidates(cfg, store):
    if store.pull(CANDIDATES):
        log(f"[a-urls] {CANDIDATES} already exists")
        return
    from huggingface_hub import hf_hub_download
    d = cfg.data
    names = (["data/preview_data/preview-00000-of-00001.parquet"] if d.use_preview else
             [f"data/train_data/train-{i:05d}-of-04627.parquet" for i in d.parquet_files])
    frames = []
    for n in names:
        log(f"[a-urls] reading {n}")
        p = hf_hub_download(d.source_repo, n, repo_type="dataset", token=env.secret("HF_TOKEN"))
        frames.append(pd.read_parquet(p, columns=["url", "org_caption", "re_caption", "sha256"]))
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)
    df["alt"] = df["org_caption"].fillna("").map(html.unescape).str.replace(r"<[^>]{0,40}>", " ", regex=True)
    df["alt"] = df["alt"].str.replace(r"\s+", " ", regex=True).str.strip()
    words = df["alt"].str.split().str.len()
    keep = (words >= d.min_words) & (words <= d.max_words)
    keep &= df["alt"].map(_english_like)
    keep &= ~df["alt"].str.contains(_FILE_RE) & ~df["alt"].str.contains(_URL_RE)
    df = df[keep].drop_duplicates("sha256").drop_duplicates("url")
    df = df.sample(frac=1.0, random_state=cfg.seed).head(int(d.n_request)).reset_index(drop=True)
    df["key"] = [f"g{i:07d}" for i in range(len(df))]
    df["domain"] = df["url"].map(_domain)
    df = df.rename(columns={"re_caption": "llava"})[["key", "url", "domain", "alt", "llava", "sha256"]]
    df.to_parquet(store.path(CANDIDATES), index=False)
    store.push(CANDIDATES)
    log(f"[a-urls] {n0} rows -> {len(df)} candidates (English, {d.min_words}-{d.max_words} words, deduplicated)")


def shards_dir(cfg) -> Path:
    """Where the image shards are: the work dir (right after download) or an attached Kaggle Dataset."""
    if cfg.data.images_dir not in (None, "auto"):
        return Path(cfg.data.images_dir)
    local = env.work_dir() / "images" / "shards"
    if list(local.glob("*.tar")) or _unpacked_shard(local / "00000"):
        return local
    for tar in sorted(env.input_dir().glob("**/00000.tar")):
        return tar.parent
    # A Kaggle Dataset made from notebook output unpacks each NNNNN.tar into a folder NNNNN/ of .jpg/.json
    for d in sorted(env.input_dir().glob("**/00000")):
        if _unpacked_shard(d):
            return d.parent
    pulled = _pull_shards(cfg)
    if pulled:
        return pulled
    raise FileNotFoundError(
        "No image shards found: none in this session, none attached, none in the store. Run the image "
        "download first (kaggle/colab_images.ipynb, docs/MAIN_STUDY.md step C1).")


SHARDS = "images/shards"  # where the image tars live in the shared store (pushed by a-download on Colab)


def _shard_cache_root() -> Path:
    # On Kaggle: outside /kaggle/working, so ~8 GB of images are never saved into the notebook's output
    return Path("/tmp/gke_cache") if env.on_kaggle() else env.work_dir()


def _pull_shards(cfg):
    """Download the image tars from the store into this session (once; other processes wait on a lock)."""
    from gke.store import Store, _lock
    store = Store(cfg)
    if not store.remote:
        return None
    remote = [f for f in store.remote_files(SHARDS) if f.endswith(".tar")]
    if not remote or f"{SHARDS}/_COMPLETE" not in store.remote_files(SHARDS):
        return None
    root = _shard_cache_root()
    local = root / SHARDS
    with _lock(root / ".locks" / "shards.lock"):
        have = {p.name for p in local.glob("*.tar")} if local.exists() else set()
        if have != {Path(f).name for f in remote}:
            log(f"[images] downloading {len(remote)} image shards from the store into {local} (a few minutes)")
            store.remote.download(SHARDS, root)
    return local


def push_shards(store):
    """Upload the downloaded tars (one commit each, so an interrupted upload keeps what finished), then a
    _COMPLETE marker: sessions only use the store's images once the marker is there."""
    local = env.work_dir() / "images" / "shards"
    tars = sorted(local.glob("*.tar"))
    if not tars:
        raise SystemExit(f"[a-download] no tar shards in {local} to push")
    for i, t in enumerate(tars, 1):
        log(f"[a-download] uploading {t.name} ({t.stat().st_size / 2 ** 20:.0f} MB, {i}/{len(tars)})")
        store.remote.upload(t, f"{SHARDS}/{t.name}")
    stats = sorted(local.glob("*_stats.json"))
    store.remote.commit([(p, f"{SHARDS}/{p.name}") for p in stats], [])
    marker = local / "_COMPLETE"
    marker.write_text(json.dumps({"n_tars": len(tars)}))
    store.remote.upload(marker, f"{SHARDS}/_COMPLETE")
    log(f"[a-download] {len(tars)} shards are in the store under {SHARDS}/; every session can now use them")


def _unpacked_shard(d: Path) -> bool:
    return d.is_dir() and next(d.glob("*.jpg"), None) is not None


def download(cfg, store):
    from img2dataset import download as i2d
    if f"{SHARDS}/_COMPLETE" in store.remote_files(SHARDS):
        log(f"[a-download] the images are already in the store ({SHARDS}/): nothing to download")
        return
    os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "50000000")  # refuse absurdly large images
    cand = store.pull(CANDIDATES, required=True)
    out = env.work_dir() / "images" / "shards"
    out.mkdir(parents=True, exist_ok=True)
    d = cfg.data
    # img2dataset writes its own "key" field, so ours travels as "gke_key"
    url_list = env.work_dir() / "images" / "url_list.parquet"
    pd.read_parquet(cand, columns=["url", "key"]).rename(columns={"key": "gke_key"}).to_parquet(url_list)
    log(f"[a-download] downloading into {out} (rerun continues where it stopped)")
    i2d(url_list=str(url_list), input_format="parquet", url_col="url", save_additional_columns=["gke_key"],
        output_format="webdataset", output_folder=str(out), processes_count=d.img2dataset.processes,
        thread_count=d.img2dataset.threads, image_size=d.image_size, resize_mode="keep_ratio",
        resize_only_if_bigger=True, encode_quality=90, number_sample_per_shard=d.shard_size,
        timeout=d.img2dataset.timeout, retries=d.img2dataset.retries, incremental_mode="incremental",
        enable_wandb=False)
    stats = [json.loads(p.read_text()) for p in out.glob("*_stats.json")]
    ok = sum(s.get("successes", 0) for s in stats)
    tot = sum(s.get("count", 0) for s in stats)
    log(f"[a-download] {ok}/{tot} images downloaded ({ok / max(1, tot):.0%})")
    if d.push_images:
        push_shards(store)


def build_index(cfg, store):
    if store.pull(META):
        log(f"[a-index] {META} already exists")
        return
    cand = pd.read_parquet(store.pull(CANDIDATES, required=True))
    sdir = shards_dir(cfg)
    rows = []
    for tar_path in sorted(sdir.glob("*.tar")):
        with tarfile.open(tar_path) as tf:
            members = {m.name: m for m in tf.getmembers()}
            for name, m in members.items():
                if not name.endswith(".jpg"):
                    continue
                stem = name[:-4]
                meta = json.loads(tf.extractfile(members[stem + ".json"]).read()) if stem + ".json" in members else {}
                if meta.get("gke_key") is None:
                    continue
                rows.append((meta["gke_key"], tar_path.name, m.offset_data, m.size))
    idx = pd.DataFrame(rows, columns=["key", "shard", "offset", "size"])
    df = cand.merge(idx, on="key", how="inner")
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(df))
    split = np.array(["spare"] * len(df), dtype=object)
    n_test, n_train = int(cfg.data.n_test), int(cfg.data.n_train)
    split[order[:n_test]] = "test"
    split[order[n_test:n_test + n_train]] = "train"
    df["split"] = split
    df = df.sort_values(["shard", "offset"]).reset_index(drop=True)
    df.to_parquet(store.path(META), index=False)
    store.push(META)
    c = df["split"].value_counts().to_dict()
    log(f"[a-index] {len(df)} images indexed: {c}")
    if c.get("train", 0) < n_train:
        log(f"[a-index] WARNING: only {c.get('train', 0)} training images (wanted {n_train}). "
            f"The study still works above ~150,000; otherwise download more URLs.")


def load_meta(store, split=None) -> pd.DataFrame:
    df = pd.read_parquet(store.pull(META, required=True))
    if split:
        df = df[df["split"].isin([split] if isinstance(split, str) else split)]
    return df.reset_index(drop=True)


class ImageReader:
    """Random access to one image; safe inside DataLoader workers.
    Tar shards (NNNNN.tar): read by (offset, size). Unpacked shards (folder NNNNN/, as Kaggle makes when a
    notebook output becomes a Dataset): find the image by its key, from the .json files next to it."""

    def __init__(self, shard_dir: Path):
        self.dir = Path(shard_dir)
        self._fh = {}
        self._idx = {}

    def __call__(self, shard, offset, size, key=None):
        from PIL import Image
        tar = self.dir / shard
        if tar.is_file():
            fh = self._fh.get(shard)
            if fh is None:
                fh = self._fh[shard] = open(tar, "rb")
            fh.seek(int(offset))
            return Image.open(io.BytesIO(fh.read(int(size)))).convert("RGB")
        if key is None:
            raise FileNotFoundError(f"{tar} is not a file and no key was given to find the unpacked image")
        return Image.open(self._unpacked(shard)[key]).convert("RGB")

    def _unpacked(self, shard):
        idx = self._idx.get(shard)
        if idx is None:
            folder = self.dir / Path(shard).stem
            idx = self._idx[shard] = self._by_name(folder)
            if idx is not None:
                return idx
            idx = {}
            for js in folder.glob("*.json"):  # slow fallback: open every .json in the folder
                k = json.loads(js.read_text()).get("gke_key")
                jpg = js.with_suffix(".jpg")
                if k is not None and jpg.exists():
                    idx[k] = jpg
            self._idx[shard] = idx
        return idx

    @staticmethod
    def _by_name(folder):
        """Map keys to files from the file names alone. img2dataset names each sample by its row in our URL
        list (shard * 10,000 + row), and our key gNNNNNNN is that same row, so int(stem) == int(key[1:]).
        Opening ~10,000 .json files per folder on Kaggle's input disk took ~8 minutes; one directory listing
        does not. Checked against a few .json files; returns None (use the slow scan) if they disagree."""
        jpgs = {}
        for name in os.listdir(folder):
            if name.endswith(".jpg") and name[:-4].isdigit():
                jpgs[f"g{int(name[:-4]):07d}"] = folder / name
        if not jpgs:
            return None
        for k in list(jpgs)[:: max(1, len(jpgs) // 5)][:5]:
            js = jpgs[k].with_suffix(".json")
            if not js.exists() or json.loads(js.read_text()).get("gke_key") != k:
                return None
        return jpgs


class ImageDataset:
    """torch-style dataset over meta rows -> (key, PIL image)."""

    def __init__(self, rows: pd.DataFrame, shard_dir: Path):
        self.rows = rows[["key", "shard", "offset", "size"]].to_records(index=False)
        self.reader = ImageReader(shard_dir)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        k, s, o, z = self.rows[i]
        return k, self.reader(s, o, z, k)


def collate_keep(batch):
    keys, imgs = zip(*batch)
    return list(keys), list(imgs)
