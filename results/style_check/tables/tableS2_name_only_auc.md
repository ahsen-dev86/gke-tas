| Trained on | Names AUC | Names vs R0 | Common nouns AUC | Common nouns vs R0 | All concepts AUC |
|---|---|---|---|---|---|
| Original alt-text | 0.850 [0.850, 0.851] | +0.000 | 0.804 [0.799, 0.810] | +0.000 | 0.809 [0.804, 0.813] |
| Florence captions only | 0.796 [0.790, 0.802] | -0.054 | 0.804 [0.802, 0.806] | -0.000 | 0.803 [0.802, 0.805] |
| Florence + 5% alt-text | 0.810 [0.806, 0.813] | -0.040 | 0.808 [0.804, 0.812] | +0.004 | 0.808 [0.805, 0.812] |
| Florence, LLM fusion | 0.811 [0.806, 0.816] | -0.039 | 0.769 [0.765, 0.774] | -0.035 | 0.773 [0.769, 0.778] |
| LLaMA captions only | 0.775 [0.770, 0.780] | -0.075 | 0.759 [0.757, 0.761] | -0.045 | 0.760 [0.759, 0.762] |
| LLaMA + 5% alt-text | 0.817 [0.811, 0.824] | -0.033 | 0.790 [0.787, 0.794] | -0.014 | 0.793 [0.789, 0.797] |
| LLaMA, LLM fusion | 0.788 [0.781, 0.795] | -0.062 | 0.751 [0.744, 0.758] | -0.053 | 0.755 [0.748, 0.762] |

Style-free queries "a photo of {concept}." for every concept with at least 5 test images: 75 names (places, organisations, brands, products, works, events) and 730 common nouns. AUC = share of non-relevant test images scored below each relevant one, averaged (0.5 = chance); it tolerates images whose alt-text does not mention the concept. Mean [min, max] over seeds 0 and 1. No rare noun has 5 test images, so rare nouns are not in this table.
