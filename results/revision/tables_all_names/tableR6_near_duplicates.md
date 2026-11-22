| Setup | Captioner | Concepts | R1 − R0, all test images | R1 − R0, near duplicates removed | Concepts left |
|---|---|---|---|---|---|
| CLIP + BERT | Florence-2 | Names | -0.055 | -0.055 | 75 |
| CLIP + BERT | Florence-2 | Common nouns | -0.004 | -0.005 | 730 |
| CLIP + BERT | LLaMA-3 | Names | -0.073 | -0.072 | 75 |
| CLIP + BERT | LLaMA-3 | Common nouns | -0.048 | -0.047 | 730 |
| CLIP + pretrained text | Florence-2 | Names | -0.038 | -0.040 | 75 |
| CLIP + pretrained text | Florence-2 | Common nouns | -0.007 | -0.008 | 730 |
| CLIP + pretrained text | LLaMA-3 | Names | -0.011 | -0.012 | 75 |
| CLIP + pretrained text | LLaMA-3 | Common nouns | -0.001 | -0.001 | 730 |
| SigLIP + BERT | Florence-2 | Names | -0.040 | -0.039 | 75 |
| SigLIP + BERT | Florence-2 | Common nouns | -0.002 | -0.001 | 730 |
| SigLIP + BERT | LLaMA-3 | Names | -0.094 | -0.093 | 75 |
| SigLIP + BERT | LLaMA-3 | Common nouns | -0.068 | -0.067 | 730 |

Test images with a training image at CLIP image-embedding cosine ≥ 0.95: 177 of 10000 (52 at ≥ 0.98).
