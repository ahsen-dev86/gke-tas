# The style check: knowledge loss or style mismatch?

## Why

Every retrieval number so far queries the test images with their **original alt-text**. A model trained on
alt-text (R0) sees queries in the style it was trained on; a model trained on AI captions (R1) does not. In both
Track B and Track C the R0→R1 drop is the same for name queries and common-object queries (names −29% vs common
−28% with Florence-2, −37% vs −39% with LLaMA-3), although Experiment 1 shows the captions lose rare concepts far
more than common ones. A uniform drop is what a style mismatch would produce. This check separates the two.

## What it measures (added to `gke/eval/harness.py`)

| Query set | Query for test image i | Favours |
| --- | --- | --- |
| `alt` (as before) | image i's original alt-text | R0 (alt-text style) |
| `llava` | the dataset's LLaMA-3 recaption of image i (all 10,000 test images) | models trained on LLaMA-3 captions |
| `florence` | our Generation-0 Florence-2 caption of image i (the 2,000 images of `a-gen0-check`) | models trained on Florence captions |
| `template` | "a photo of {name}" for each concept with ≥ 5 test images | neither: no caption style |

For `template`, the old R@5 asked each relevant image to beat all 10,000 others, and an image whose alt-text never
mentions the concept counts as "wrong" even when it shows it. Every model scored ~3%. The new **AUC** (the share of
non-relevant images scored below each relevant one; 0.5 = chance) tolerates those missing labels. It is reported
for names, rare nouns and common nouns separately: that split is the selectivity test.

## The run (~2 GPU hours, T4 x2, any member's GPU notebook)

Add one cell after the setup cell (comment out every other session line) and Save & Run All:

```
%%bash
set -e
python -m gke --set train.keep_ckpt=true --set "eval.query_sets=[alt,template,llava,florence]" --set eval.min_concept_images=5 b-batch --loop florence_main --inits bert --strategies R0,R1,R4,R13 --seeds 0,1 --tag sty
python -m gke --set train.keep_ckpt=true --set "eval.query_sets=[alt,template,llava,florence]" --set eval.min_concept_images=5 b-batch --loop llava --inits bert --strategies R0,R1,R4,R13 --seeds 0,1 --tag sty
```

14 training runs (R0 is shared by both loops), CLIP image tower + BERT text tower, seeds 0 and 1. The `sty` tag
gives them their own run ids: `c-stats` ignores tagged runs, so Track B and C's statistics do not change.
`keep_ckpt` keeps each trained text tower in the store (`runs/<id>/text_tower.pt`, ~440 MB each), so any further
evaluation can be done without retraining. Each run's log prints `llava-style queries … R@5` and
`name-only queries AUC: … names … rare nouns … common nouns`.

## How to read it

1. **`llava` queries, R0 vs R1 (LLaMA-3 loop).** If R1 matches or beats R0 here, the alt-text gap was largely
   style. If R0 still wins clearly, R1 lost something beyond style.
2. **Name-only AUC, R0 vs R1, by group.** Knowledge loss predicts a larger drop for names and rare nouns than for
   common nouns. A drop of the same size, or none, points to style.
3. **R4 and R13** show whether random retention and LLM fusion keep their ordering on style-matched and
   style-free queries.
