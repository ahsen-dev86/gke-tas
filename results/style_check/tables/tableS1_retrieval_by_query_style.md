| Trained on | Alt-text queries | Florence-style queries (n=2,000) | LLaMA-style queries | LLaMA-style, name slice |
|---|---|---|---|---|
| Original alt-text | 0.449 [0.449, 0.449] | 0.406 [0.398, 0.414] | 0.481 [0.478, 0.484] | 0.503 [0.496, 0.510] |
| Florence captions only | 0.320 [0.318, 0.322] | 0.663 [0.657, 0.669] | 0.568 [0.563, 0.573] | 0.573 [0.570, 0.576] |
| Florence + 5% alt-text | 0.377 [0.377, 0.378] | 0.654 [0.654, 0.655] | 0.590 [0.586, 0.594] | 0.601 [0.595, 0.607] |
| Florence, LLM fusion | 0.379 [0.379, 0.380] | 0.566 [0.557, 0.576] | 0.672 [0.668, 0.676] | 0.689 [0.689, 0.689] |
| LLaMA captions only | 0.275 [0.272, 0.278] | 0.536 [0.534, 0.538] | 0.823 [0.823, 0.823] | 0.841 [0.838, 0.844] |
| LLaMA + 5% alt-text | 0.375 [0.372, 0.378] | 0.541 [0.534, 0.548] | 0.816 [0.814, 0.818] | 0.830 [0.828, 0.832] |
| LLaMA, LLM fusion | 0.346 [0.342, 0.350] | 0.535 [0.527, 0.542] | 0.789 [0.788, 0.789] | 0.803 [0.801, 0.805] |

Text-to-image R@5 on the 10,000 held-out images, mean [min, max] over seeds 0 and 1. Each query is a caption of the image it should retrieve, written in one style: the image's original alt-text, our Florence-2 caption of it (only the 2,000 images of the Generation-0 check have one), or the dataset's LLaMA-3 recaption of it. For each query style, the model trained in that style wins (alt-text: R0; Florence-style: Florence captions only; LLaMA-style: LLaMA captions only).
