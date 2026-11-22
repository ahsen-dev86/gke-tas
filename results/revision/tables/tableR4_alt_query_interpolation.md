| Captioner | Strategy | Orig. words / image | Alt-query R@5 | Recovery | Adv. linear (pts) | Adv. log (pts) |
|---|---|---|---|---|---|---|
| Florence-2 | R8 | 0.310 | 0.350 | 22% | -11.8 | -12.7 |
| Florence-2 | R10 | 1.070 | 0.390 | 54% | -0.6 | -2.8 |
| Florence-2 | R11 | 0.830 | 0.393 | 56% | +5.2 | +3.6 |
| Florence-2 | R12 | 0.310 | 0.335 | 10% | -23.7 | -24.6 |
| Florence-2 | R13 | 2.960 | 0.378 | 44% | -32.9 | -34.4 |
| LLaMA-3 | R12 | 0.310 | 0.300 | 14% | -19.2 | -22.2 |
| LLaMA-3 | R13 | 1.880 | 0.347 | 41% | -32.6 | -33.4 |

CLIP + BERT, alt-text queries, style-check runs (3 seeds). Random curve points: R1, R3, R4, R5, R5b, R0 where run. Linear = interpolation in words, log = in log(1 + words).
