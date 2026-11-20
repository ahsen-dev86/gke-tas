| Setup | id | Strategy | Original words / image | All queries R@5 | Name queries R@5 | Rare concepts R@5 | Common concepts R@5 | Flickr text-to-image R@5 | COCO text-to-image R@5 | Recovery (all) | Recovery (names) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP + BERT | R1 | LLaMA-3 captions only | 0 | 0.275 ± 0.003 | 0.319 ± 0.003 | 0.332 ± 0.004 | 0.266 ± 0.004 | 0.630 ± 0.005 | 0.385 ± 0.001 | – | – |
| CLIP + BERT | R12 | Names appended | 0.31 | 0.300 ± 0.003 | 0.359 ± 0.005 | 0.344 ± 0.003 | 0.288 ± 0.004 | 0.632 ± 0.002 | 0.383 ± 0.001 | 0.14 | 0.21 |
| CLIP + BERT | R4 | Random 5% | 0.54 | 0.374 ± 0.002 | 0.428 ± 0.005 | 0.406 ± 0.017 | 0.364 ± 0.001 | 0.623 ± 0.001 | 0.383 ± 0.002 | 0.57 | 0.57 |
| CLIP + BERT | R13 | LLM fusion | 1.88 | 0.348 ± 0.003 | 0.417 ± 0.009 | 0.418 ± 0.002 | 0.333 ± 0.002 | 0.607 ± 0.003 | 0.361 ± 0.003 | 0.42 | 0.52 |
| CLIP + BERT | R5 | Random 20% | 2.15 | 0.409 ± 0.003 | 0.465 ± 0.001 | 0.434 ± 0.018 | 0.399 ± 0.004 | 0.619 ± 0.004 | 0.369 ± 0.005 | 0.77 | 0.77 |
| CLIP + BERT | R2 | 50/50 mix | 5.4 | 0.433 ± 0.003 | 0.492 ± 0.006 | 0.462 ± 0.016 | 0.422 ± 0.004 | 0.599 ± 0.004 | 0.345 ± 0.004 | 0.91 | 0.91 |
| CLIP + BERT | R0 | Original alt-text | 10.76 | 0.448 ± 0.001 | 0.508 ± 0.005 | 0.486 ± 0.007 | 0.437 ± 0.000 | 0.514 ± 0.015 | 0.256 ± 0.007 | – | – |
| CLIP + pretrained text | R1 | LLaMA-3 captions only | 0 | 0.754 ± 0.001 | 0.802 ± 0.000 | 0.805 ± 0.009 | 0.744 ± 0.002 | 0.861 ± 0.002 | 0.613 ± 0.001 | – | – |
| CLIP + pretrained text | R12 | Names appended | 0.31 | 0.760 ± 0.002 | 0.814 ± 0.001 | 0.826 ± 0.008 | 0.749 ± 0.003 | 0.859 ± 0.000 | 0.612 ± 0.001 | 0.08 | 0.15 |
| CLIP + pretrained text | R4 | Random 5% | 0.54 | 0.808 ± 0.002 | 0.861 ± 0.006 | 0.868 ± 0.005 | 0.798 ± 0.001 | 0.864 ± 0.002 | 0.614 ± 0.002 | 0.66 | 0.71 |
| CLIP + pretrained text | R13 | LLM fusion | 1.88 | 0.774 ± 0.003 | 0.827 ± 0.002 | 0.837 ± 0.004 | 0.763 ± 0.003 | 0.849 ± 0.001 | 0.598 ± 0.002 | 0.25 | 0.3 |
| CLIP + pretrained text | R5 | Random 20% | 2.15 | 0.821 ± 0.002 | 0.868 ± 0.001 | 0.874 ± 0.005 | 0.811 ± 0.002 | 0.865 ± 0.004 | 0.615 ± 0.002 | 0.81 | 0.79 |
| CLIP + pretrained text | R2 | 50/50 mix | 5.4 | 0.829 ± 0.001 | 0.880 ± 0.003 | 0.874 ± 0.010 | 0.819 ± 0.001 | 0.864 ± 0.004 | 0.612 ± 0.003 | 0.92 | 0.94 |
| CLIP + pretrained text | R0 | Original alt-text | 10.76 | 0.836 ± 0.002 | 0.885 ± 0.002 | 0.894 ± 0.007 | 0.826 ± 0.002 | 0.855 ± 0.001 | 0.590 ± 0.001 | – | – |
| SigLIP + BERT | R1 | LLaMA-3 captions only | 0 | 0.356 ± 0.010 | 0.362 ± 0.006 | 0.361 ± 0.014 | 0.354 ± 0.010 | 0.649 ± 0.007 | 0.401 ± 0.005 | – | – |
| SigLIP + BERT | R4 | Random 5% | 0.54 | 0.428 ± 0.006 | 0.438 ± 0.005 | 0.433 ± 0.022 | 0.426 ± 0.006 | 0.641 ± 0.007 | 0.391 ± 0.004 | 0.55 | 0.53 |
| SigLIP + BERT | R13 | LLM fusion | 1.88 | 0.400 ± 0.000 | 0.433 ± 0.005 | 0.425 ± 0.009 | 0.393 ± 0.000 | 0.603 ± 0.007 | 0.363 ± 0.005 | 0.33 | 0.49 |
| SigLIP + BERT | R0 | Original alt-text | 10.76 | 0.488 ± 0.004 | 0.507 ± 0.004 | 0.534 ± 0.020 | 0.483 ± 0.006 | 0.516 ± 0.010 | 0.266 ± 0.005 | – | – |

Mean ± SD over 3 seeds (SD of the 3 training seeds only). 100k training pairs, 10k held-out images; text-to-image R@5. Recovery = (s − R1) / (R0 − R1), per seed, then averaged. Flickr/COCO are zero-shot benchmarks. R0 for CLIP + BERT was trained in Track C's run (commit e19ed06), the other R0s here (commit 9ff13fb).
