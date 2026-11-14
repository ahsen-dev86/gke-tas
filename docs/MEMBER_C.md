> **Superseded.** This page describes the pre-pilot plan. The main study is run as described in [MAIN_STUDY.md](MAIN_STUDY.md).

# Member C: concepts, evaluation, analysis

You build what everyone measures with (concepts, anchors, the evaluation sets, benchmarks), run the
CPU-side studies (E0, simulation), and turn the ledger into the paper's numbers.
Notebook: `kaggle/member_C.ipynb`.

## Week 1 (CPU: Accelerator None)

```
!python -m gke --member C c-e0          # ~20 min: entity and rare-noun retention, alt-text vs LLaMA-3 (100k rows)
!python -m gke --member C c-sim         # ~5 min: the motivating model under 5 conditions -> analysis/sim.csv
!python -m gke --member C c-concepts    # as soon as A's meta.parquet exists: concepts, vocabulary, anchors
```

E0's `entity_retention` is the real-world target A calibrates the Generation-0 captioner against.
After `c-concepts`, open `data/gen0/vocab.parquet` and check the junk filter by eye: the `real` column should
be False for typos, SEO strings and codes. Extend `STOP_NOUNS` in `gke/text/concepts.py` if needed (PR,
and tell A and B, because anchors change).

## Week 2 (GPU T4 x2; attach gke-images)

```
!python -m gke --member C c-bench --encoder clip    # ImageNet, Rendered SST2, Let It Wag!, COCO, Flickr30K
!python -m gke --member C c-rewrite                  # AI-style query for each of the 20k held-out images
!python -m gke --member C c-ocr                      # text-in-image slice (EasyOCR, held-out images only)
!python -m gke --member C c-handcheck                # 300 anchors to check by hand -> handcheck/anchors.csv
```

After `c-rewrite`, read 50 random rows of `eval/queries/aistyle_test.parquet` next to their alt-text: the
rewriter must not invent facts (in the smoke test a tiny model added "across the Himalayas" to a train
photo). If more than a few do, tighten the prompt in `gke/eval/rewrite.py` or use a larger model
(`eval.rewrite_model`), and rerun.

These should exist **before B's main grid**, because each training run is evaluated once, with whatever is
there. (If something lands late, B can rerun the affected runs with a `--tag`.)
Repeat `c-bench --encoder siglip` before B starts Y1.

Not yet covered: iNaturalist and Google Landmarks are not on Hugging Face in a ready format. Adding them is
your Tier-2 task (a `wds_cls` or `hf_cls` entry in `configs/base.yaml` under `eval.benchmarks`).

## Every week

```
!python -m gke --member C c-capmetrics --loop florence_s0   # what the captions still say, per generation
!python -m gke --member C c-stats                           # recovery table + paired comparisons
!python -m gke --member C c-figures                         # the five paper figures -> figures/*.png
!python -m gke results                                      # everything in one CSV
```

`c-figures` draws, from whatever exists so far: (1) erosion per knowledge type for R1, (2) entity and
rare-noun retention of plain vs anchored captions, (3) recovery vs alt-text words per image (random retention
as a curve, every other fix as a point), (4) the fix-by-type map, (5) the simulation. Each PNG has a CSV of
exactly the numbers it plots next to it. `python tests/test_figures.py` renders all five from made-up numbers
if you want to change the plotting code without real results.

`c-stats` writes `analysis/recovery.csv` (recovery = (strategy - R1) / (R0 - R1) per metric) and
`analysis/comparisons.csv` (paired cluster bootstrap over concepts, Holm-corrected, for R10 vs R11,
R7 vs R4, R10 vs R12, R10 vs R8, R7 vs R5, R10 vs R5b, R11 vs R4). Download them from the store for plots.

Hand-checks: fill `handcheck/anchors.csv` (300 rows, y/n) and, with A, `handcheck/gen0_captions_*.csv`.
Upload the filled sheets back to the store under `handcheck/filled/` (any member, via the HF website).
