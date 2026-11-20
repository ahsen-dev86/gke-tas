| arm | captioner | trained on | loss at step 1 | loss, last 10 logs |
|---|---|---|---|---|
| Gentle fine-tune (lr 2e-6) | 0 | alt-text mix | 1.863 | 1.864 |
| Gentle fine-tune (lr 2e-6) | 1 | its own previous captions | 0.252 | 0.229 |
| Gentle fine-tune (lr 2e-6) | 2 | its own previous captions | 0.186 | 0.221 |
| Strong fine-tune (lr 2e-5) | 0 | alt-text mix | 1.831 | 1.779 |
| Strong fine-tune (lr 2e-5) | 1 | its own previous captions | 0.251 | 0.216 |
| Strong fine-tune (lr 2e-5) | 2 | its own previous captions | 0.110 | 0.185 |

Captioning loss during each generation's fine-tune (312 steps). On its own previous captions the loss starts near 0.2, against ~1.8 on alt-text: the model already reproduces its own output, so the fine-tune changes little and later generations copy the first.
