| Setup | Captioner | Concepts | Seeds | R0 AUC | R1 AUC | R1 − R0 [95% CI] | Above-chance ability lost | R4 (5% alt): AUC; recovery | R13 (fusion): AUC; recovery |
|---|---|---|---|---|---|---|---|---|---|
| CLIP + BERT | Florence-2 | Names | 3 | 0.850 | 0.795 | -0.055 [-0.081, -0.031] | 16% [9%, 23%] | 0.808; rec. 23% [7%, 37%] | 0.810; rec. 27% [-17%, 54%] |
| CLIP + BERT | Florence-2 | Common nouns | 3 | 0.807 | 0.803 | -0.004 [-0.010, +0.001] | 1% [-0%, 3%] | 0.806; rec. n/a (no gap) | 0.774; rec. n/a (no gap) |
| CLIP + BERT | LLaMA-3 | Names | 3 | 0.850 | 0.778 | -0.073 [-0.094, -0.053] | 21% [15%, 28%] | 0.818; rec. 56% [42%, 69%] | 0.784; rec. 8% [-13%, 29%] |
| CLIP + BERT | LLaMA-3 | Common nouns | 3 | 0.807 | 0.760 | -0.048 [-0.055, -0.041] | 16% [13%, 18%] | 0.790; rec. 63% [57%, 69%] | 0.747; rec. -26% [-39%, -16%] |
| CLIP + pretrained text | Florence-2 | Names | 3 | 0.839 | 0.801 | -0.038 [-0.062, -0.017] | 11% [5%, 18%] | 0.815; rec. 37% [27%, 54%] | 0.835; rec. 89% [66%, 134%] |
| CLIP + pretrained text | Florence-2 | Common nouns | 3 | 0.801 | 0.794 | -0.007 [-0.011, -0.002] | 2% [1%, 4%] | 0.797; rec. n/a (no gap) | 0.791; rec. n/a (no gap) |
| CLIP + pretrained text | LLaMA-3 | Names | 3 | 0.839 | 0.828 | -0.011 [-0.024, +0.000] | 3% [-0%, 7%] | 0.842; rec. 125% [74%, 150%] | 0.824; rec. -31% [-65%, 16%] |
| CLIP + pretrained text | LLaMA-3 | Common nouns | 3 | 0.801 | 0.800 | -0.001 [-0.005, +0.002] | 0% [-1%, 2%] | 0.806; rec. n/a (no gap) | 0.792; rec. n/a (no gap) |
| SigLIP + BERT | Florence-2 | Names | 3 | 0.817 | 0.777 | -0.040 [-0.059, -0.022] | 13% [7%, 19%] | 0.785; rec. 20% [7%, 32%] | 0.760; rec. -44% [-141%, 1%] |
| SigLIP + BERT | Florence-2 | Common nouns | 3 | 0.800 | 0.798 | -0.002 [-0.007, +0.003] | 1% [-1%, 2%] | 0.796; rec. n/a (no gap) | 0.757; rec. n/a (no gap) |
| SigLIP + BERT | LLaMA-3 | Names | 1 | 0.817 | 0.722 | -0.094 [-0.118, -0.073] | 30% [23%, 37%] | 0.774; rec. 54% [45%, 65%] | not run |
| SigLIP + BERT | LLaMA-3 | Common nouns | 1 | 0.800 | 0.732 | -0.068 [-0.074, -0.062] | 23% [21%, 25%] | 0.762; rec. 45% [41%, 49%] | not run |

Style-free name-only queries, per-concept AUC averaged over seeds; 95% CIs from 2,000 paired bootstrap resamples of concepts (75 names, 730 common nouns). Above-chance ability lost = (R0 − R1) / (R0 − 0.5). Recovery = (fix − R1) / (R0 − R1), shown only where the gap exceeds 0.01 AUC.
