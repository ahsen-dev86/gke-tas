| Setup | Captioner | Names used | R0 AUC | R1 AUC | R1 − R0 [95% CI] |
|---|---|---|---|---|---|
| CLIP + BERT | Florence-2 | all 75 detected | 0.850 | 0.795 | -0.055 [-0.083, -0.030] |
| CLIP + BERT | Florence-2 | real names (53) | 0.873 | 0.836 | -0.036 [-0.060, -0.017] |
| CLIP + BERT | Florence-2 | real, not image sources (50) | 0.872 | 0.843 | -0.029 [-0.053, -0.013] |
| CLIP + BERT | LLaMA-3 | all 75 detected | 0.850 | 0.778 | -0.073 [-0.095, -0.053] |
| CLIP + BERT | LLaMA-3 | real names (53) | 0.873 | 0.825 | -0.048 [-0.068, -0.032] |
| CLIP + BERT | LLaMA-3 | real, not image sources (50) | 0.872 | 0.822 | -0.050 [-0.070, -0.034] |
| CLIP + pretrained text | Florence-2 | all 75 detected | 0.839 | 0.801 | -0.038 [-0.062, -0.017] |
| CLIP + pretrained text | Florence-2 | real names (53) | 0.863 | 0.833 | -0.030 [-0.045, -0.015] |
| CLIP + pretrained text | Florence-2 | real, not image sources (50) | 0.860 | 0.831 | -0.030 [-0.045, -0.014] |
| CLIP + pretrained text | LLaMA-3 | all 75 detected | 0.839 | 0.828 | -0.011 [-0.025, +0.000] |
| CLIP + pretrained text | LLaMA-3 | real names (53) | 0.863 | 0.846 | -0.017 [-0.029, -0.006] |
| CLIP + pretrained text | LLaMA-3 | real, not image sources (50) | 0.860 | 0.842 | -0.018 [-0.031, -0.006] |
| SigLIP + BERT | Florence-2 | all 75 detected | 0.817 | 0.777 | -0.040 [-0.061, -0.021] |
| SigLIP + BERT | Florence-2 | real names (53) | 0.837 | 0.811 | -0.026 [-0.047, -0.009] |
| SigLIP + BERT | Florence-2 | real, not image sources (50) | 0.834 | 0.813 | -0.021 [-0.041, -0.006] |
| SigLIP + BERT | LLaMA-3 | all 75 detected | 0.817 | 0.722 | -0.094 [-0.117, -0.072] |
| SigLIP + BERT | LLaMA-3 | real names (53) | 0.837 | 0.744 | -0.093 [-0.124, -0.067] |
| SigLIP + BERT | LLaMA-3 | real, not image sources (50) | 0.834 | 0.743 | -0.091 [-0.122, -0.066] |

Name-only AUC gap on the detector's 75 names, on the 53 judged real names in the hand check (data/names_checked.csv), and on those minus 3 names that only label the image's source (Pinterest, Shutterstock, Reuters).
