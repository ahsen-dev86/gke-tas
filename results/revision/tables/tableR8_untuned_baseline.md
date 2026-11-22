| Captions | Model | Names AUC | Names vs untuned [95% CI] | Common AUC | Common vs untuned [95% CI] | Let-It-Wag top-1 |
|---|---|---|---|---|---|---|
| alt-text | R0 | 0.863 | +0.029 [+0.017, +0.041] | 0.801 | +0.023 [+0.019, +0.027] | 0.270 |
| Florence-2 | R1 | 0.833 | -0.001 [-0.017, +0.015] | 0.794 | +0.016 [+0.011, +0.022] | 0.204 |
| Florence-2 | R4 | 0.844 | +0.010 [-0.006, +0.024] | 0.797 | +0.020 [+0.015, +0.025] | 0.232 |
| Florence-2 | R13 | 0.859 | +0.025 [+0.012, +0.039] | 0.791 | +0.014 [+0.009, +0.019] | 0.224 |
| alt-text | R0 | 0.863 | +0.029 [+0.017, +0.040] | 0.801 | +0.023 [+0.019, +0.027] | 0.270 |
| LLaMA-3 | R1 | 0.846 | +0.012 [+0.000, +0.023] | 0.800 | +0.022 [+0.018, +0.026] | 0.188 |
| LLaMA-3 | R4 | 0.859 | +0.025 [+0.016, +0.036] | 0.806 | +0.028 [+0.024, +0.032] | 0.207 |
| LLaMA-3 | R13 | 0.843 | +0.009 [-0.003, +0.022] | 0.792 | +0.014 [+0.010, +0.018] | 0.220 |
| (none) | untuned | 0.834 | – | 0.778 | – | 0.279 |

CLIP + pretrained text encoder, style-free queries. Each fine-tuned model compared with CLIP's text encoder before any fine-tuning (paired concept bootstrap).
