| Setup | id | Strategy | Original words / image | All queries | Name queries | Common concepts | Rare concepts | Random curve covers this budget |
|---|---|---|---|---|---|---|---|---|
| CLIP + BERT | R12 | Names appended | 0.31 | -18.5 [-18.5, -18.4] | -11.5 [-15.2, -8.5] | -19.8 [-20.3, -18.8] | -19.9 [-29.0, -11.3] | yes |
| CLIP + BERT | R13 | LLM fusion | 1.88 | -32.3 [-34.0, -29.5] | -22.2 [-28.1, -16.6] | -35.1 [-36.6, -32.9] | -7.7 [-19.2, +4.5] | yes |
| CLIP + BERT | R2 | 50/50 mix | 5.4 | +5.2 [+3.9, +6.1] | +5.6 [+2.6, +9.0] | +5.2 [+4.0, +6.4] | +5.3 [-7.5, +25.1] | no (gap 2.15 to 10.76 words) |
| CLIP + pretrained text | R12 | Names appended | 0.31 | -30.1 [-31.3, -27.9] | -26.0 [-30.2, -22.9] | -31.3 [-32.9, -29.1] | -17.4 [-24.0, -12.7] | yes |
| CLIP + pretrained text | R13 | LLM fusion | 1.88 | -53.8 [-57.5, -50.5] | -47.5 [-48.0, -46.6] | -55.4 [-59.3, -51.5] | -41.7 [-52.6, -31.5] | yes |
| CLIP + pretrained text | R2 | 50/50 mix | 5.4 | +3.5 [+1.6, +4.6] | +7.3 [+3.7, +11.2] | +3.2 [+0.5, +5.0] | -8.5 [-18.8, +11.1] | no (gap 2.15 to 10.76 words) |

Advantage over random retention at the same number of original words per image, in percentage points of the R1→R0 gap: mean over 3 seeds [min, max]. Above 0 = better than keeping that much original text at random. The random curve has points at 0 (R1), 0.54 (R4) and 2.15 (R5) words, plus R0 (10.76 words, recovery 1). R2 (5.4 words) falls in the gap between R5 and R0: the true random curve is concave, so the straight line used here lies below it and R2's advantage is overstated. Treat R2 as unmatched. Zero-shot benchmarks are left out: for the pretrained tower R0 and R1 differ by under 0.01 on Flickr and COCO, so a recovery ratio is meaningless there (see table 1 for the absolute values). SigLIP has only R4 and R13, no random curve, so it has no matched-budget row (table 1 has recovery).
