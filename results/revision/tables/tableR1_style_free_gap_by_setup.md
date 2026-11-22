| Setup | Captioner | Concepts | Seeds | R0 AUC | R1 AUC | R1 − R0 [95% CI] | Above-chance ability lost | R4 (5% alt): AUC; recovery | R13 (fusion): AUC; recovery |
|---|---|---|---|---|---|---|---|---|---|
| CLIP + BERT | Florence-2 | Names | 3 | 0.873 | 0.836 | -0.036 [-0.059, -0.016] | 10% [5%, 16%] | 0.841; rec. 13% [-1%, 27%] | 0.837; rec. 2% [-77%, 45%] |
| CLIP + BERT | Florence-2 | Common nouns | 3 | 0.807 | 0.803 | -0.004 [-0.010, +0.001] | 1% [-0%, 3%] | 0.806; rec. n/a (no gap) | 0.774; rec. n/a (no gap) |
| CLIP + BERT | LLaMA-3 | Names | 3 | 0.873 | 0.825 | -0.048 [-0.068, -0.032] | 13% [8%, 18%] | 0.853; rec. 60% [41%, 84%] | 0.812; rec. -27% [-53%, -3%] |
| CLIP + BERT | LLaMA-3 | Common nouns | 3 | 0.807 | 0.760 | -0.048 [-0.055, -0.041] | 16% [13%, 18%] | 0.790; rec. 63% [57%, 69%] | 0.747; rec. -26% [-39%, -16%] |
| CLIP + pretrained text | Florence-2 | Names | 3 | 0.863 | 0.833 | -0.030 [-0.046, -0.015] | 8% [4%, 12%] | 0.844; rec. 36% [28%, 55%] | 0.859; rec. 87% [61%, 120%] |
| CLIP + pretrained text | Florence-2 | Common nouns | 3 | 0.801 | 0.794 | -0.007 [-0.011, -0.002] | 2% [1%, 4%] | 0.797; rec. n/a (no gap) | 0.791; rec. n/a (no gap) |
| CLIP + pretrained text | LLaMA-3 | Names | 3 | 0.863 | 0.846 | -0.017 [-0.030, -0.006] | 5% [2%, 8%] | 0.859; rec. 79% [60%, 108%] | 0.843; rec. -14% [-53%, 16%] |
| CLIP + pretrained text | LLaMA-3 | Common nouns | 3 | 0.801 | 0.800 | -0.001 [-0.005, +0.002] | 0% [-1%, 2%] | 0.806; rec. n/a (no gap) | 0.792; rec. n/a (no gap) |
| SigLIP + BERT | Florence-2 | Names | 3 | 0.837 | 0.811 | -0.026 [-0.046, -0.010] | 8% [3%, 14%] | 0.813; rec. 10% [-12%, 26%] | 0.781; rec. -114% [-334%, -25%] |
| SigLIP + BERT | Florence-2 | Common nouns | 3 | 0.800 | 0.798 | -0.002 [-0.007, +0.003] | 1% [-1%, 2%] | 0.796; rec. n/a (no gap) | 0.757; rec. n/a (no gap) |
| SigLIP + BERT | LLaMA-3 | Names | 1 | 0.837 | 0.744 | -0.093 [-0.124, -0.067] | 28% [20%, 37%] | 0.799; rec. 59% [48%, 74%] | not run |
| SigLIP + BERT | LLaMA-3 | Common nouns | 1 | 0.800 | 0.732 | -0.068 [-0.074, -0.062] | 23% [21%, 25%] | 0.762; rec. 45% [41%, 49%] | not run |

Style-free name-only queries, per-concept AUC averaged over seeds; 95% CIs from 2,000 paired bootstrap resamples of concepts (75 names, 730 common nouns). Above-chance ability lost = (R0 − R1) / (R0 − 0.5). Recovery = (fix − R1) / (R0 − R1), shown only where the gap exceeds 0.01 AUC.
