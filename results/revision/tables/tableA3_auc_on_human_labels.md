| Labels | Names | R0 AUC | Florence-2 R1 AUC | LLaMA-3 R1 AUC | Florence-2: R1 − R0 [95% CI] | LLaMA-3: R1 − R0 [95% CI] |
|---|---|---|---|---|---|---|
| Alt-text labels, all 20 names | 20 | 0.884 | 0.852 | 0.830 | -0.032 [-0.082, -0.001] | -0.054 [-0.098, -0.021] |
| Alt-text labels, the names kept under strict human labels | 9 | 0.909 | 0.895 | 0.871 | -0.014 [-0.037, +0.008] | -0.038 [-0.092, +0.003] |
| Human labels, strict (both annotators say yes) | 9 | 0.987 | 0.987 | 0.940 | +0.001 [-0.008, +0.008] | -0.046 [-0.112, -0.004] |
| Human labels, lenient (either says yes) | 16 | 0.985 | 0.987 | 0.966 | +0.002 [-0.003, +0.006] | -0.019 [-0.054, +0.005] |

CLIP + BERT, kept text towers of seeds 0 and 1 (AUC averaged over the two). A name is used only if it has at least 3 positive images under that labelling. Strict: unsure answers and disagreements are left out. Test images that nobody annotated count as negatives. Intervals: bootstrap over names. Names kept under strict labels: ford, chevrolet, sony, honda, cadillac, nfl, dodge, chrysler, japan.
