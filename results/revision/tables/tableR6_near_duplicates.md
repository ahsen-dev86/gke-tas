| Setup | Captioner | Concepts | R1 − R0, all test images | R1 − R0, near duplicates removed | Concepts left |
|---|---|---|---|---|---|
| CLIP + BERT | Florence-2 | Names | -0.036 | -0.037 | 53 |
| CLIP + BERT | Florence-2 | Common nouns | -0.004 | -0.005 | 730 |
| CLIP + BERT | LLaMA-3 | Names | -0.048 | -0.048 | 53 |
| CLIP + BERT | LLaMA-3 | Common nouns | -0.048 | -0.047 | 730 |
| CLIP + pretrained text | Florence-2 | Names | -0.030 | -0.032 | 53 |
| CLIP + pretrained text | Florence-2 | Common nouns | -0.007 | -0.008 | 730 |
| CLIP + pretrained text | LLaMA-3 | Names | -0.017 | -0.017 | 53 |
| CLIP + pretrained text | LLaMA-3 | Common nouns | -0.001 | -0.001 | 730 |
| SigLIP + BERT | Florence-2 | Names | -0.026 | -0.026 | 53 |
| SigLIP + BERT | Florence-2 | Common nouns | -0.002 | -0.001 | 730 |
| SigLIP + BERT | LLaMA-3 | Names | -0.093 | -0.092 | 53 |
| SigLIP + BERT | LLaMA-3 | Common nouns | -0.068 | -0.067 | 730 |

Test images with a training image at CLIP image-embedding cosine ≥ 0.95: 177 of 10000 (52 at ≥ 0.98).
