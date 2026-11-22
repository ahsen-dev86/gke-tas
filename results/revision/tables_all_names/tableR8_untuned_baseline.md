| Captions | Model | Names AUC | Names vs untuned [95% CI] | Common AUC | Common vs untuned [95% CI] | Let-It-Wag top-1 |
|---|---|---|---|---|---|---|
| alt-text | R0 | 0.839 | +0.035 [+0.020, +0.051] | 0.801 | +0.023 [+0.019, +0.027] | 0.270 |
| Florence-2 | R1 | 0.801 | -0.003 [-0.023, +0.017] | 0.794 | +0.016 [+0.011, +0.022] | 0.204 |
| Florence-2 | R4 | 0.815 | +0.011 [-0.007, +0.028] | 0.797 | +0.020 [+0.015, +0.025] | 0.232 |
| Florence-2 | R13 | 0.835 | +0.031 [+0.012, +0.051] | 0.791 | +0.014 [+0.009, +0.019] | 0.224 |
| alt-text | R0 | 0.839 | +0.035 [+0.020, +0.051] | 0.801 | +0.023 [+0.019, +0.027] | 0.270 |
| LLaMA-3 | R1 | 0.828 | +0.024 [+0.009, +0.040] | 0.800 | +0.022 [+0.018, +0.026] | 0.188 |
| LLaMA-3 | R4 | 0.842 | +0.038 [+0.024, +0.054] | 0.806 | +0.028 [+0.024, +0.032] | 0.207 |
| LLaMA-3 | R13 | 0.824 | +0.020 [+0.006, +0.036] | 0.792 | +0.014 [+0.010, +0.019] | 0.220 |
| (none) | untuned | 0.804 | – | 0.778 | – | 0.279 |

CLIP + pretrained text encoder, style-free queries. Each fine-tuned model compared with CLIP's text encoder before any fine-tuning (paired concept bootstrap).
