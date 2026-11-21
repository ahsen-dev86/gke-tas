# Style check: is the measured loss knowledge, or caption style?

Tracks B and C measure the cost of AI captions by querying test images with their **original alt-text**. That
favours a model trained on alt-text (R0) simply because the queries look like its training text. In both tracks
the R0 → AI-caption drop was the same for name queries and common-object queries, which is what a style mismatch
would produce. This check separates the two. Design and run instructions: `docs/STYLE_CHECK.md`.

14 training runs (CLIP image tower, BERT text tower, 100k pairs, seeds 0 and 1, tag `sty`, commits `9a860a3` /
`19fdd01`): R0 (alt-text), and R1 (AI captions only), R4 (AI captions + 5% alt-text at random) and R13 (LLM fusion)
for both Florence-2 and LLaMA-3 captions. Every trained text tower is kept in the store (`runs/<id>__sty/text_tower.pt`).

```
python results/style_check/make_figures.py
```

## Folder

| Path | What |
| --- | --- |
| `data/style_runs.csv` | the 14 `sty` runs from the store's ledger (`results/all_results.csv`) |
| `figures/`, `tables/` | outputs (PNG + PDF; CSV + Markdown) |

## Figures and tables

| File | Shows |
| --- | --- |
| `figS1_retrieval_by_query_style`, `tableS1` | R@5 with alt-text, Florence-style and LLaMA-style queries of the same images |
| `figS2_name_only_auc`, `tableS2` | AUC on style-free name-only queries, names vs common nouns (dashed line: R0 on names; dotted: R0 on common nouns) |
| `figS3_selective_gap` | the AI-caption models' AUC gap to R0, names vs common nouns |
| `tableS3` | how much of each gap random retention (R4) and LLM fusion (R13) recover |

## Findings

1. **Most of the alt-text retrieval gap is query style.** For each query style, the model trained in that style
   wins: alt-text queries R0 0.449; Florence-style queries Florence-only 0.663 (R0 0.406); LLaMA-style queries
   LLaMA-only 0.823 (R0 0.481). The 28–39% "loss" in Tracks B and C is therefore not a measure of knowledge.
2. **On style-free name-only queries the loss is real and selective.** Names: R0 0.850, Florence-only 0.796
   (−0.054), LLaMA-only 0.775 (−0.075). Common nouns: R0 0.804, Florence-only 0.804 (no loss), LLaMA-only 0.759
   (−0.045). With Florence-2 captions the model keeps its common-object knowledge entirely and loses only names;
   with LLaMA-3 captions it loses more on names than on common nouns. Relative to chance (0.5), training on AI
   captions removes 15% (Florence-2) to 21% (LLaMA-3) of the model's ability to tell images of a named thing from
   other images. Seeds agree to within 0.012.
3. **The query format does not favour R0 by itself.** The same "a photo of …" queries give R0 and the
   Florence-only model identical AUC on common nouns (0.804 vs 0.804), so R0's advantage on names is knowledge.
4. **Random retention repairs part of the name loss; LLM fusion damages general concepts.** Keeping 5% alt-text at
   random recovers 26% (Florence-2) and 56% (LLaMA-3) of the name gap and, with LLaMA-3, 69% of the common-noun gap.
   LLM fusion recovers a similar share of names with Florence-2 (28%) but only 17% with LLaMA-3, and it lowers
   common-noun AUC below the AI-caption-only model with both captioners (0.769 vs 0.804; 0.751 vs 0.759).

## Caveats

- 75 names and 730 common nouns have at least 5 test images; no rare noun does, so the rare-concept claim rests on
  Experiment 1 (caption level) only.
- Two seeds; the seed ranges are small (tables S1–S2) but there is no per-concept significance test yet. The kept
  text towers allow one without retraining.
- One image tower (CLIP ViT-B/32) and a BERT text tower. The CLIP pretrained text tower and SigLIP (Track B) were not
  part of this check.
- LLaMA-3 captions average 50 words and the name-only queries 4, so part of LLaMA's common-noun drop may still be a
  length effect; Florence-2 captions (9 words) have no such gap.
- Florence-style queries exist for only the 2,000 test images of the Generation-0 check.
