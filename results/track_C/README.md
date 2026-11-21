# Track C results: Experiment 3, the preservation strategies

Florence-2 recaptioning (one round) of 100,000 Recap-DataComp training images; a CLIP image tower (frozen) with a
BERT text tower trained on each caption set; 12 strategies × 3 seeds = 36 runs; evaluated on 10,000 held-out
images. Runs: C2 (captions, 6.4 h) and C3 (training, 5.3 h) on Kaggle 2× T4, code commit `e19ed06`.

> **Read with [`../style_check/`](../style_check/README.md).** Every retrieval number here queries the test images
> with their alt-text, which favours the alt-text model by style as well as knowledge. The style check shows most of
> the R0 → R1 gap is style; the knowledge loss, measured with style-free name-only queries, is concentrated on
> names. Comparisons between strategies on the same captions (e.g. LLM fusion vs random retention) still hold.

Regenerate everything (a few seconds, CPU):

```
python results/track_C/make_figures.py
```

## Folder

| Path | What |
| --- | --- |
| `data/recovery.csv`, `data/matched_budget.csv`, `data/comparisons.csv` | `c-stats` outputs, copied from the store (`analysis/`) |
| `data/runs_from_log.csv` | R@5 per run parsed from the C3 log (the only source for R0's own numbers) |
| `data/caption_metrics.csv` | caption-side metrics parsed from the C2 log |
| `figures/` | PNG (300 dpi) and PDF of every figure, sized for an IEEE two-column page |
| `tables/` | the same tables as CSV and Markdown |
| `make_figures.py` | builds `figures/` and `tables/` from `data/` |

## Strategies

| id | Name in figures | Training captions |
| --- | --- | --- |
| R0 | Original alt-text | the web alt-text (upper reference) |
| R1 | AI captions only | Florence captions for every image (lower reference) |
| R3 / R4 / R5 / R5b | Random 1% / 5% / 20% / 50% | AI captions, with that share of images keeping their alt-text at random |
| R2 | 50/50 mix | each image's caption drawn from alt-text or AI caption with equal chance |
| R8 | Anchoring only | AI captions; images with names get an anchored caption (names forced into it) |
| R10 | TAS (targeted + anchoring) | 5% of images keep alt-text, chosen to cover the concepts the AI captions lose, plus anchoring |
| R11 | Random + anchoring | 5% random alt-text plus anchoring (R10 without the targeting) |
| R12 | Names appended | AI caption with the alt-text's names appended as text |
| R13 | LLM fusion | Qwen2.5-1.5B merges the alt-text and the AI caption into one caption |

## Figures

| File | Shows | Takeaway |
| --- | --- | --- |
| `fig1_caption_retention` | share of the alt-text's names and rare nouns still in the AI caption | plain recaptions keep 14% of names and 8% of rare nouns; anchored ones keep 99% / 67% |
| `fig2_retrieval_by_strategy` | alt-text→image R@5 per strategy, all queries and name queries | AI captions only: 0.321 vs 0.448 for the alt-text (names 0.361 vs 0.508), a 28% relative loss |
| `fig3_recovery_vs_budget` | recovered share of that loss vs original words kept per image | about one original word in ten recovers over half the loss; everything except fusion and appended names sits on the random-retention curve |
| `fig4_matched_budget_advantage` | advantage over random retention at the same budget (dots = seeds) | TAS ≈ 0 overall, +7 on names; random + anchoring +4 / +6; LLM fusion −32 / −13 |
| `fig5_tradeoff_names_vs_benchmarks` | name-query R@5 against Flickr/COCO zero-shot R@5 | original text costs generic-benchmark accuracy (AI captions score higher there); random retention traces the frontier, LLM fusion is inside it on both axes |
| `fig6_retrieval_by_concept_group` | R@5 by query group for the main strategies | the same ordering holds for names and common concepts; the rare-concept group is small and noisy |

## Tables

- `table1_strategies`: mean ± SD over 3 seeds for every metric, plus recovery on all and name queries.
- `table2_matched_budget`: advantage over random retention per metric, mean [min, max] over seeds.
- `table3_paired_comparisons`: paired bootstrap over 312 concepts with Holm correction. No TAS comparison is
  significant except TAS vs names appended in one seed.
- `table4_caption_metrics`: caption-side retention and the Generation-0 captioner check.

## Main findings (for the write-up)

1. **Recaptioning drops most names and rare nouns** (14% and 8% kept), and **the loss reaches the trained
   model**: alt-text retrieval falls from 0.448 to 0.321 R@5 overall and from 0.508 to 0.361 on names.
2. **It is a trade-off, not pure damage.** AI captions score higher than alt-text on Flickr and COCO zero-shot
   retrieval (0.62 vs 0.51 and 0.38 vs 0.26 R@5), so keeping original text buys name/concept retrieval at a cost
   on generic benchmarks.
3. **How much original text is kept matters; which captions are kept does not.** About one original word in ten
   recovers 55% of the loss. TAS's targeted selection does no better than random selection at the same budget
   (−0.3% of the gap overall; no paired comparison significant).
4. **Anchoring gives a small gain on name queries** (+6 to +7% of the gap, about one R@5 point) whether the
   kept captions are chosen by TAS or at random.
5. **LLM fusion is dominated:** at 3 original words per image it recovers 45% of the loss where random
   retention recovers ~75%, and for its name-query score it is also lower on Flickr and COCO than random
   retention (inside the frontier in fig5).

## Caveats

- The style-neutral "template" queries are excluded: every strategy, the alt-text included, scored ~3–4% R@5, so
  they measure nothing. Their columns stay in the raw CSVs only.
- R0 has no row in `recovery.csv`. Its alt-text R@5 is measured (log); its rare, common and zero-shot values are
  derived by inverting the recovery formula, and agree across strategies to within ~0.005.
- Anchored-caption retention (fig1) is over the 20,636 training images that have anchors; plain retention is over
  all 100,000.
- The rare-concept slice is small: per-seed values swing widely. Report it as inconclusive.
- One captioner (Florence-2), one image tower (CLIP), BERT text tower. Track B tests a real recaptioner (LLaMA-3)
  and a second image tower (SigLIP).
