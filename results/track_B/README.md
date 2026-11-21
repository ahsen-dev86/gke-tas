# Track B results: Experiment 2, the downstream cost of a real recaptioner

What happens to a model trained on **LLaMA-3 recaptions** (the captions shipped with Recap-DataComp-1B) instead of the
original alt-text, and how much does keeping a little original text win back?

> **Read with [`../style_check/`](../style_check/README.md)** (added after this track). All retrieval numbers here
> query the test images with their alt-text, which favours the alt-text model by style as well as knowledge: with
> LLaMA-style queries the LLaMA-only model scores 0.82 R@5 against the alt-text model's 0.48. The "no selective loss"
> finding below is a property of alt-text queries; with style-free name-only queries the loss is larger for names
> (−0.075 AUC) than for common nouns (−0.045). Comparisons between strategies on the same captions still hold.

100,000 training pairs, 10,000 held-out images, three seeds (0-2), 650 training steps. Three setups:

| Setup | Image tower (frozen) | Text tower (trained) | Strategies run |
| --- | --- | --- | --- |
| CLIP + BERT (primary) | CLIP ViT-B/32 | BERT, text only | R0 R1 R2 R4 R5 R12 R13 |
| CLIP + pretrained text | CLIP ViT-B/32 | CLIP's own text tower, fine-tuned | R0 R1 R2 R4 R5 R12 R13 |
| SigLIP + BERT (encoder check) | SigLIP ViT-B/16 | BERT, text only | R0 R1 R4 R13 |

54 runs in all (51 from Track B, plus Track C's three R0 CLIP + BERT runs, which are the same reference). Code commit of
the Track B runs: `9ff13fb`; Track C's R0 runs: `e19ed06`. The Track B training session took about 9.7 h wall-clock on
Kaggle 2x T4 (two runs at a time, 11-30 min each); all runs finished, none failed.

Regenerate everything (a few seconds, CPU):

```
python results/track_B/make_figures.py
```

The script also **cross-checks** itself: it stops if its recovery numbers differ from the store's `recovery.csv`, or its
matched-budget numbers for R12 and R13 differ from the store's `matched_budget.csv`.

## Folder

| Path | What |
| --- | --- |
| `data/all_results.csv` | the store's `results/all_results.csv`: every run record of every track (103 rows), unchanged. The script keeps the 54 Experiment 2 runs |
| `data/recovery.csv`, `data/matched_budget.csv` | `c-stats` outputs, unchanged (they also hold Track C's rows; the script keeps `loop == llava`) |
| `tables/` | tables as CSV and Markdown |
| `figures/` | PNG (300 dpi) and PDF of every figure, sized for an IEEE page |
| `make_figures.py` | builds `tables/` and `figures/` from `data/` |

`comparisons.csv` (paired bootstrap) is not here: `c-stats` only computes the TAS comparisons, so it has no Track B rows.

## Strategies

| id | Name in figures | Training captions | Original words / image |
| --- | --- | --- | --- |
| R0 | Original alt-text | the web alt-text (upper reference) | 10.76 |
| R1 | LLaMA-3 captions only | LLaMA-3 caption for every image (lower reference) | 0 |
| R4 / R5 | Random 5% / 20% | LLaMA-3 captions, with that share of images keeping their alt-text at random | 0.54 / 2.15 |
| R2 | 50/50 mix | each caption drawn from alt-text or LLaMA-3 with equal chance | 5.40 |
| R12 | Names appended | LLaMA-3 caption with the alt-text's names appended as text | 0.31 |
| R13 | LLM fusion | Qwen2.5-1.5B merges alt-text and LLaMA-3 caption into one caption | 1.88 |

"Original words" counts alt-text words that reach training. All retrieval numbers are **text-to-image R@5 on queries
made from the original alt-text** of the 10,000 held-out images. Slices: names 1,490 queries, rare concepts 308, numbers
3,881, common objects 8,271. Anchored strategies (R8, R10, R11) are Track C's: LLaMA-3 captions have no anchored version.

## Tables

- `table1_strategies`: mean ± SD over 3 seeds for every metric, plus recovery on all and name queries.
- `table2_selective_loss`: R0 vs R1 per slice, as points and as % of R0, and the selective gap.
- `table3_matched_budget`: advantage over random retention at the same number of original words (R12, R13, R2; CLIP only).

## Figures

| File | Shows |
| --- | --- |
| `fig1_retrieval_by_strategy` | R@5 per strategy in each setup, all queries and name queries |
| `fig2_loss_by_slice` | share of R0's R@5 lost with LLaMA-3 captions only, by slice and setup |
| `fig3_recovery_vs_budget` | recovered share of that loss against original words kept; random retention is the grey line |
| `fig4_matched_budget_advantage` | advantage over random retention at the same budget (dots = seeds) |
| `fig5_tradeoff_names_vs_benchmarks` | name-query R@5 against zero-shot Flickr / COCO R@5 |

## Main findings (for the write-up)

1. **Training on LLaMA-3 captions instead of the alt-text costs retrieval of the original text, in every setup.**
   All-query R@5 falls from 0.448 to 0.275 (CLIP + BERT, -39% of R0), from 0.488 to 0.356 (SigLIP + BERT, -27%) and from
   0.836 to 0.754 (CLIP + pretrained text, -10%). With the same BERT tower, LLaMA-3 captions cost more than Track C's
   Florence-2 captions (R1 0.275 here, 0.321 there).
2. **The loss is nearly uniform across concept types; there is no clear selective loss of names.** In points, the names
   lose 1.9 [1.6, 2.3] more than common objects with CLIP + BERT, 1.7 [1.1, 2.5] with SigLIP + BERT and 0.1 with the
   pretrained tower. These gaps are smaller than the test set's own sampling error (about 3-4 points, table 2), and as a
   share of R0 the names lose slightly *less* than common objects with CLIP + BERT (37% vs 39%). Report it as "no
   evidence of selectivity", not as a positive result.
3. **The pretrained text tower is largely protected** (-10% against -39%): it already knows the concepts, so retraining
   on weaker captions costs little. BERT, trained from text only, shows the effect.
4. **A little original text recovers a lot, and the ordering holds across encoders.** Random 5% (0.54 words per image)
   recovers 57% (CLIP + BERT), 66% (pretrained) and 55% (SigLIP + BERT) of the all-query loss. The order R1 < R13 < R4 < R0
   is the same for CLIP + BERT and SigLIP + BERT.
5. **LLM fusion is dominated.** At 1.88 words per image it recovers 42% / 25% / 33% (CLIP + BERT / pretrained / SigLIP),
   less than random 5% with 3.5 times fewer original words (57% / 66% / 55%). Against random retention at its own budget
   it is 32 and 54 points of the gap below (all queries, CLIP + BERT / pretrained; fig. 4). Appending the names as text
   (R12) also lies below the random curve (-19 and -30 points).
6. **Keeping original text costs generic benchmark accuracy with a BERT tower.** Zero-shot Flickr R@5 is 0.630 with
   LLaMA-3 captions and 0.514 with alt-text (CLIP + BERT); COCO 0.385 vs 0.256; SigLIP + BERT 0.649 vs 0.516. The pretrained
   tower shows almost no such cost (Flickr 0.861 vs 0.855). This is the trade-off Track C found with Florence-2.

## Caveats

- **Seeds only.** SD and ranges are over 3 training seeds. They do not include sampling error from the 10,000-image test
  set, and there are no paired per-concept tests for Track B (they need `runs/<id>/per_concept.parquet` from the store).
  Table 2's last column is a rough upper bound on that sampling error, not a significance test.
- **R2 is not matched-budget.** The random curve was measured at 0, 0.54 and 2.15 words per image (R1, R4, R5), and R2 keeps
  5.4. The store's `matched_budget.csv` compares R2 with a flat extension of R5, which overstates it. This script adds R0
  as the curve's end point, which still overstates R2 because the true curve is concave. Treat R2 as "not matched"
  (table 3 says so). R12 and R13 are inside the measured range, and the script reproduces the store's values for them.
- **Zero-shot recovery is not computed.** For the pretrained tower R0 and R1 differ by under 0.01 on Flickr and COCO, so a
  recovery ratio is meaningless there. Absolute zero-shot values are in table 1. The Let-It-Wag and Rendered SST2 columns
  (in `all_results.csv`) are near chance for the BERT towers and are not used.
- **SigLIP has no random curve** (R4 and R13 only), so it has no matched-budget row.
- **Two commits, same code.** CLIP + BERT's R0 comes from Track C's run (commit `e19ed06`); every other run is commit
  `9ff13fb`. `git diff e19ed06 9ff13fb` shows no change to `gke/`, `configs/` or `requirements.txt` (only result files were
  added in between), so the R0 reference is comparable.
- **Pretrained tower.** CLIP's pretrained text tower was trained on web text before this experiment, so its high R0 (0.836)
  is not comparable with the BERT towers.
- The style-neutral "template" queries are excluded, as in Track C. One recaptioner (LLaMA-3), one image tower per row.
