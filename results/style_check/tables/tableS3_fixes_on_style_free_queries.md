| Captioner | Fix | Name gap (R0 − R1) | Name gap recovered | Common-noun gap (R0 − R1) | Common gap recovered | Common nouns vs R1 |
|---|---|---|---|---|---|---|
| Florence-2 | Random 5% alt-text | 0.054 | 26% | +0.000 | n/a (no gap) | +0.004 |
| Florence-2 | LLM fusion | 0.054 | 28% | +0.000 | n/a (no gap) | -0.035 |
| LLaMA-3 | Random 5% alt-text | 0.075 | 56% | +0.045 | 69% | +0.032 |
| LLaMA-3 | LLM fusion | 0.075 | 17% | +0.045 | -17% | -0.008 |

On the style-free name-only queries (AUC, mean of seeds 0 and 1). Recovered = (fix − R1) / (R0 − R1). With Florence-2 captions there is no common-noun gap to recover; LLM fusion lowers common-noun AUC below the AI-caption-only model with both captioners.
