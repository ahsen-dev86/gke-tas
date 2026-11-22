"""Annotation packs for the IEEE Access revision: two small human checks done by two co-authors independently.

    python -m gke r-annotate        # GPU (scores) + the image shards; writes /kaggle/working/annotation_pack.zip

1. Relevance check. The style-free test calls a test image relevant to a name when its alt-text mentions the name.
   For 20 of the 53 hand-checked names we show annotators, without the alt-text, (a) every test image whose
   alt-text mentions the name and (b) the 15 other test images the models score highest for that name, and ask
   whether each image shows the named thing. The models' scores for these names are saved, so the AUC can be
   recomputed on the human labels later without a GPU.
2. Anchoring check. 100 training images with an anchored Florence-2 caption: does the name forced into the caption
   fit the image, and is the caption otherwise right?

The zip has for_annotators/ (two identical workbooks per check, one per annotator, and INSTRUCTIONS.md) and
private/ (the answer key and the scores; not for annotators).
"""
import io
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gke import env
from gke.config import _wrap
from gke.data.gen0 import ImageReader, load_meta, shards_dir
from gke.eval.harness import TEMPLATE, test_table
from gke.log import log
from gke.train.embed import load_emb

N_PLACES, N_CANDIDATES, N_ANCHORED, SEED = 10, 15, 100, 0
SOURCES = {"pinterest", "shutterstock", "reuters"}  # name the image's source, not something shown
THUMB = 260
OUT = "analysis/revision/annotation"


def _pick_names():
    chk = pd.read_csv(env.REPO_ROOT / "results" / "revision" / "data" / "names_checked.csv")
    real = chk[(chk["is_real_name (y/n)"] == "y") & ~chk["concept"].isin(SOURCES)]
    typ = real["type (place/org/brand/product/work/event/other)"]
    brands = real.loc[typ != "place", "concept"].tolist()             # 9 brands and the NFL
    places = real.loc[typ == "place", "concept"].tolist()
    return brands + sorted(random.Random(SEED).sample(places, N_PLACES))


def _towers(cfg, store, dev):
    from gke.train.textenc import TextTower
    out = {}
    for rel in sorted(f for f in store.remote_files("runs/") if f.endswith("/text_tower.pt")):
        rid = rel.split("/")[1]
        loop, _, strategy, enc_init, seed, *_ = rid.split("__")
        enc, init = enc_init.split("-", 1)
        if (enc, init) != ("clip", "bert"):
            continue
        c = _wrap(dict(cfg))
        c["train"] = dict(cfg.train, encoder=enc, text_init=init)
        t = TextTower(_wrap(c), enc, init, 512).to(dev)
        p = store.pull(rel, required=True)
        t.load_state_dict(torch.load(p, map_location=dev))
        Path(p).unlink(missing_ok=True)
        out[rid] = t.eval()
    log(f"[annotate] {len(out)} kept text towers")
    return out


def _thumb(img):
    img = img.copy()
    img.thumbnail((THUMB, THUMB))
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=85)
    return b.getvalue()


def _workbook(path, title, columns, rows, image_col, questions, widths):
    """rows: list of dicts with column values; the image column holds JPEG bytes."""
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = title
    ws.append(columns)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="F2F2F2")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for col, opts in questions.items():
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(rows) + 1}")
    for r, row in enumerate(rows, start=2):
        for j, name in enumerate(columns):
            if name == image_col:
                continue
            cell = ws.cell(row=r, column=j + 1, value=row.get(name, ""))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        im = XLImage(io.BytesIO(row[image_col]))  # a fresh stream per workbook: openpyxl closes it on save
        ws.add_image(im, f"{chr(65 + columns.index(image_col))}{r}")
        ws.row_dimensions[r].height = THUMB * 0.75 + 6
    wb.save(path)


INSTRUCTIONS = """# Two short annotation tasks

Thank you for helping. Each of you works **alone**: please do not compare answers until both of you have
finished. There are no right answers we are hoping for; mark what you see.

You get four files. Fill in the two with your number (annotator 1 or annotator 2) and send them back as they are.

| File | Rows | Time |
| --- | --- | --- |
| `relevance_annotator_N.xlsx` | about 400 images | about 1.5 hours |
| `anchoring_annotator_N.xlsx` | 100 images | about 1 hour |

Each answer column has a drop-down list. Use only those values. The notes column is optional.

## Task 1: relevance

Each row shows one image and one name (a place, a brand or the NFL). Answer one question:

**Does this image show the named thing, or something clearly identified as it?**

- **yes**: you can see it or clearly tell it is there. Examples: a recognisable landmark or view of the place,
  a car of that brand (the badge or a model you recognise), the brand's logo or product, readable text in the
  image that names it.
- **no**: nothing in the image shows or identifies it. A generic street, beach or room counts as **no** even if
  it could be in that place.
- **unsure**: you cannot decide, for example a car whose make you cannot tell.

Judge the image only. You may search the web to check what a landmark, logo or car model looks like, but do not
search for the image itself.

## Task 2: anchoring

Each row shows a training image, its original web text (alt-text), the names the captioning model was told to
mention, and the caption it wrote. Answer three questions:

1. **Does the image fit the named thing?** (yes / no / can't tell)
   **yes** if the image shows it or is clearly consistent with it (a Honda badge for "Honda", a view of Paris for
   "Paris"). **no** if the image contradicts it (the caption says "Nokia" but the phone is clearly a Samsung).
   **can't tell** if nothing in the image shows either way (a generic hotel room for "Dubai").
2. **Apart from the name, does the caption describe the image correctly?** (yes / partly / no)
3. **Does the caption attach the name to the wrong thing?** (yes / no)
   For example "a Ford dog" or calling a phone a car brand. Answer **no** if the name is attached to the right
   thing, even if you cannot confirm it from the image.

## When you are done

Send both files back to Ahsan. Please do not edit the item_id column or reorder rows.
"""


def run(cfg, store):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path("/kaggle/working" if env.on_kaggle() else store.root) / "annotation_pack"
    shutil.rmtree(root, ignore_errors=True)
    (root / "for_annotators").mkdir(parents=True)
    (root / "private").mkdir()
    rng = random.Random(SEED)
    reader = ImageReader(shards_dir(cfg))
    meta = load_meta(store).set_index("key")
    image = lambda k: reader(meta.at[k, "shard"], meta.at[k, "offset"], meta.at[k, "size"], k)

    # ------------------------------------------------------------ task 1: relevance
    names = _pick_names()
    emb, keys = load_emb(store, "clip", "test")
    V = torch.from_numpy(emb).to(dev).float()
    t, _ = test_table(cfg, store)
    t = t.set_index("key").loc[keys].reset_index()
    members = {n: np.array([n in es for es in t["ents"]]) for n in names}
    towers = _towers(cfg, store, dev)
    scores = {}
    with torch.no_grad():
        for rid, tw in towers.items():
            T = tw.encode([TEMPLATE.format(n) for n in names], dev)
            scores[rid] = (T @ V.T).cpu().numpy().astype(np.float32)
    np.savez_compressed(root / "private" / "relevance_scores.npz", names=np.array(names), keys=np.array(keys),
                        runs=np.array(list(scores)), scores=np.stack([scores[r] for r in scores]),
                        members=np.stack([members[n] for n in names]))
    ranks = np.mean([np.argsort(np.argsort(-s, axis=1), axis=1) for s in scores.values()], axis=0)
    items = []
    for j, n in enumerate(names):
        rel = list(np.where(members[n])[0])
        cand = [i for i in np.argsort(ranks[j]) if not members[n][i]][:N_CANDIDATES]
        group = [(i, "alt-text mentions it") for i in rel] + [(i, "high model score") for i in cand]
        rng.shuffle(group)
        items += [(n, i, why) for i, why in group]
    rows, key_rows = [], []
    for item_id, (n, i, why) in enumerate(items, start=1):
        k = keys[i]
        rows.append({"item_id": item_id, "name": n, "image": _thumb(image(k)),
                     "Does the image show it?": "", "notes": ""})
        key_rows.append({"item_id": item_id, "name": n, "key": k, "source": why, "alt": t.at[i, "alt"]})
    pd.DataFrame(key_rows).to_csv(root / "private" / "relevance_key.csv", index=False, encoding="utf-8-sig")
    cols = ["item_id", "name", "image", "Does the image show it?", "notes"]
    for a in (1, 2):
        _workbook(root / "for_annotators" / f"relevance_annotator_{a}.xlsx", "relevance", cols, rows, "image",
                  {"D": ["yes", "no", "unsure"]}, [8, 16, 36, 18, 30])
    log(f"[annotate] relevance: {len(rows)} images for {len(names)} names")

    (root / "for_annotators" / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    try:
        _anchoring(cfg, store, root, meta, image)
    except Exception as e:  # the relevance pack is the important one: still zip it
        log(f"[annotate] anchoring pack failed ({type(e).__name__}: {e}); the relevance pack is complete")
    _zip(root)


def _anchoring(cfg, store, root, meta, image):
    from gke.text import concepts as C
    anc = C.load(store, "anchors")
    con = C.load(store, "concepts").set_index("key")
    anchored = pd.read_parquet(store.pull("captions/florence_main/gen1/anchored.parquet", required=True))
    train = set(load_meta(store, "train")["key"])
    anc = anc[(anc["prefix"] != "") & anc["key"].isin(train) & anc["key"].isin(set(anchored["key"]))]
    has_name = anc["key"].map(lambda k: len(con.at[k, "ents"]) > 0 if k in con.index else False)
    pick = anc[has_name].sample(N_ANCHORED, random_state=SEED)
    cap = anchored.set_index("key")["caption"]
    rows, key_rows = [], []
    for item_id, r in enumerate(pick.itertuples(index=False), start=1):
        rows.append({"item_id": item_id, "image": _thumb(image(r.key)), "alt-text": meta.at[r.key, "alt"],
                     "names the model had to mention": ", ".join(r.anchors), "caption": cap[r.key],
                     "Q1 image fits the name?": "", "Q2 caption right apart from the name?": "",
                     "Q3 name attached to the wrong thing?": "", "notes": ""})
        key_rows.append({"item_id": item_id, "key": r.key, "anchors": ", ".join(r.anchors), "caption": cap[r.key]})
    pd.DataFrame(key_rows).to_csv(root / "private" / "anchoring_key.csv", index=False, encoding="utf-8-sig")
    cols = ["item_id", "image", "alt-text", "names the model had to mention", "caption", "Q1 image fits the name?",
            "Q2 caption right apart from the name?", "Q3 name attached to the wrong thing?", "notes"]
    for a in (1, 2):
        _workbook(root / "for_annotators" / f"anchoring_annotator_{a}.xlsx", "anchoring", cols, rows, "image",
                  {"F": ["yes", "no", "can't tell"], "G": ["yes", "partly", "no"], "H": ["yes", "no"]},
                  [8, 36, 30, 22, 34, 14, 16, 16, 24])
    log(f"[annotate] anchoring: {len(rows)} images")


def _zip(root):
    z = root.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in root.rglob("*"):
            if p.is_file():
                f.write(p, p.relative_to(root.parent))
    log(f"[annotate] -> {z} ({z.stat().st_size / 1e6:.1f} MB): download it from the Output tab")
