| arm | gen | mode | names kept % | rare nouns kept % | vocab | mean length | distinct-2 |
|---|---|---|---|---|---|---|---|
| Strong fine-tune (lr 2e-5) | 1 | plain | 14.10 | 8.30 | 13547 | 9.17 | 0.25 |
| Strong fine-tune (lr 2e-5) | 1 | anchored | 98.80 | 68.20 | 10803 | 8.03 | 0.71 |
| Strong fine-tune (lr 2e-5) | 2 | plain | 13.90 | 8.50 | 13288 | 9.15 | 0.25 |
| Strong fine-tune (lr 2e-5) | 2 | anchored | 98.80 | 68.80 | 9806 | 7.31 | 0.68 |
| Strong fine-tune (lr 2e-5) | 3 | plain | 13.90 | 8.50 | 13282 | 9.13 | 0.25 |
| Strong fine-tune (lr 2e-5) | 3 | anchored | 98.80 | 68.10 | 9262 | 7.02 | 0.67 |
| Gentle fine-tune (lr 2e-6) | 1 | plain | 14.20 | 8.00 | 14335 | 9.05 | 0.26 |
| Gentle fine-tune (lr 2e-6) | 1 | anchored | 98.80 | 64.80 | 11144 | 7.82 | 0.74 |
| Gentle fine-tune (lr 2e-6) | 2 | plain | 13.90 | 7.30 | 13854 | 9.03 | 0.25 |
| Gentle fine-tune (lr 2e-6) | 2 | anchored | 98.80 | 65.40 | 10230 | 6.89 | 0.74 |
| Gentle fine-tune (lr 2e-6) | 3 | plain | 13.70 | 7.30 | 13764 | 8.99 | 0.25 |
| Gentle fine-tune (lr 2e-6) | 3 | anchored | 98.80 | 65.10 | 9861 | 6.64 | 0.73 |

20,000 training images, 3 generations: each generation's captioner is fine-tuned on the previous generation's own captions, then recaptions the images. Plain captions: all 20,000 images; anchored: the 4,138 images with names to anchor. Retention is measured on the 3,539 images whose alt-text has a name (769 with a rare noun).
