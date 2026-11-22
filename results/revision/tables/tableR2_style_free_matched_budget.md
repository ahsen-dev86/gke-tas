| Captioner | Strategy | Orig. words / image | Names AUC | Names adv. (linear) | Names adv. (log) | Common AUC | Common adv. (linear) | Common adv. (log) |
|---|---|---|---|---|---|---|---|---|
| Florence-2 | R3 | 0.110 | 0.840 | (curve) | (curve) | 0.803 | (curve) | (curve) |
| Florence-2 | R4 | 0.540 | 0.841 | (curve) | (curve) | 0.806 | (curve) | (curve) |
| Florence-2 | R5 | 2.150 | 0.851 | (curve) | (curve) | 0.806 | (curve) | (curve) |
| Florence-2 | R5b | 5.370 | 0.860 | (curve) | (curve) | 0.810 | (curve) | (curve) |
| Florence-2 | R8 | 0.310 | 0.861 | 57% [22%, 91%] | 57% [26%, 93%] | 0.804 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R10 | 1.070 | 0.863 | 53% [32%, 74%] | 50% [28%, 73%] | 0.806 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R11 | 0.830 | 0.866 | 64% [37%, 91%] | 63% [35%, 90%] | 0.808 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R12 | 0.310 | 0.856 | 42% [15%, 80%] | 42% [13%, 75%] | 0.802 | n/a (no gap) | n/a (no gap) |
| Florence-2 | R13 | 2.960 | 0.837 | -44% [-144%, 1%] | -46% [-136%, 0%] | 0.774 | n/a (no gap) | n/a (no gap) |
| LLaMA-3 | R4 | 0.540 | 0.853 | (curve) | (curve) | 0.790 | (curve) | (curve) |
| LLaMA-3 | R5 | 2.150 | 0.860 | (curve) | (curve) | 0.796 | (curve) | (curve) |
| LLaMA-3 | R12 | 0.310 | 0.829 | -26% [-42%, -10%] | -29% [-46%, -12%] | 0.756 | -43% [-48%, -39%] | -46% [-52%, -42%] |
| LLaMA-3 | R13 | 1.880 | 0.812 | -98% [-129%, -77%] | -99% [-128%, -77%] | 0.747 | -101% [-115%, -90%] | -101% [-114%, -90%] |

CLIP + BERT, style-free name-only queries. Advantage = recovery minus the random-retention curve's recovery at the same original-word budget, in points of the R1–R0 gap, with the curve interpolated linearly in words or in log(1 + words). 95% CIs from paired concept bootstrap. For Florence-2 common nouns R1 already equals R0, so recovery there is undefined and the advantage is noise.
