| Captioner | Strategy | Orig. words / image | Names AUC | Names adv. (linear) | Names adv. (log) | Common AUC | Common adv. (linear) | Common adv. (log) |
|---|---|---|---|---|---|---|---|---|
| Florence-2 | R3 | 0.110 | 0.799 | (curve) | (curve) | 0.803 | (curve) | (curve) |
| Florence-2 | R4 | 0.540 | 0.808 | (curve) | (curve) | 0.806 | (curve) | (curve) |
| Florence-2 | R5 | 2.150 | 0.822 | (curve) | (curve) | 0.806 | (curve) | (curve) |
| Florence-2 | R5b | 5.370 | 0.836 | (curve) | (curve) | 0.810 | (curve) | (curve) |
| Florence-2 | R8 | 0.310 | 0.840 | 67% [47%, 102%] | 67% [46%, 98%] | 0.804 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R10 | 1.070 | 0.842 | 53% [35%, 85%] | 51% [32%, 81%] | 0.806 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R11 | 0.830 | 0.842 | 57% [36%, 93%] | 56% [35%, 90%] | 0.808 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R12 | 0.310 | 0.824 | 38% [23%, 60%] | 37% [22%, 59%] | 0.802 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R13 | 2.960 | 0.810 | -28% [-76%, 1%] | -30% [-78%, -2%] | 0.774 | n/a (no gap) | n/a (no gap) |
| LLaMA-3 | R4 | 0.540 | 0.818 | (curve) | (curve) | 0.790 | (curve) | (curve) |
| LLaMA-3 | R5 | 2.150 | 0.833 | (curve) | (curve) | 0.796 | (curve) | (curve) |
| LLaMA-3 | R12 | 0.310 | 0.794 | -9% [-22%, 2%] | -12% [-25%, -2%] | 0.756 | -43% [-48%, -39%] | -46% [-52%, -42%] |
| LLaMA-3 | R13 | 1.880 | 0.784 | -65% [-88%, -43%] | -66% [-89%, -43%] | 0.747 | -101% [-114%, -89%] | -101% [-116%, -89%] |

CLIP + BERT, style-free name-only queries. Advantage = recovery minus the random-retention curve's recovery at the same original-word budget, in points of the R1–R0 gap, with the curve interpolated linearly in words or in log(1 + words). 95% CIs from paired concept bootstrap. For Florence-2 common nouns R1 already equals R0, so recovery there is undefined and the advantage is noise.
