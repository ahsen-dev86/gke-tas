# Results: the whole study in one place

Each folder has its own data, a `make_figures.py` that rebuilds its figures and tables in seconds, and a README with
findings and caveats. This page is the map and the overall story for the write-up.

| Folder | Experiment | Question |
| --- | --- | --- |
| [`track_A/`](track_A/README.md) | Exp 1 | How much do real AI recaptions (LLaMA-3, Recap-DataComp) drop from the original alt-text? |
| [`track_A/`](track_A/README.md) | Exp 4 | Does the loss compound when a captioner is retrained on its own captions for several generations? |
| [`track_B/`](track_B/README.md) | Exp 2 | Training on LLaMA-3 recaptions: cost, recovery, two image towers, two text towers |
| [`track_C/`](track_C/README.md) | Exp 3 | Training on Florence-2 recaptions: which preservation strategy works, at a matched budget |
| [`style_check/`](style_check/README.md) | Control | Is the measured loss knowledge, or caption style? |

## Setup in one paragraph

Recap-DataComp-1B rows give each web image its original alt-text and a LLaMA-3-based recaption. We downloaded
121,094 images (100,000 train, 10,000 test), recaptioned the training images once with a Florence-2 captioner
fine-tuned on alt-text, and trained a text tower (BERT; also CLIP's pretrained text tower and a SigLIP image tower
in Track B) against frozen image embeddings on each caption set: the original alt-text (R0), AI captions only (R1),
AI captions with a share of images keeping their alt-text at random (1–50%), mixes, name anchoring, targeted
retention (TAS), names appended, and LLM fusion of alt-text and AI caption. 3 seeds per configuration
(2 in the style check), about 100 training runs in all, on Kaggle T4s.

## The story (for the write-up)

1. **Recaptioning removes most named and rare content from the captions.** LLaMA-3 recaptions keep 6.6% of the
   alt-text's names and 2.7% of its rare nouns by the automatic measure; a hand check of 100 pairs puts real name
   retention at 18.8% (95% CI 12–29%), i.e. ~80% of names lost. The rarer a concept, the more often it is dropped
   (2.5% of nouns seen once are kept vs 36% of nouns seen ~500 times). [Track A]
2. **The loss does not compound across generations.** Three generations of self-training keep retention flat,
   even with a 10× stronger fine-tune: a captioner reproduces its own captions (fine-tune loss ~0.2 vs ~1.8 on
   alt-text), so later generations copy the first. [Track A, Exp 4]
3. **The standard measurement is confounded by caption style.** Querying test images with their alt-text makes
   AI-caption models look 28–39% worse; querying the same images in each model's own caption style reverses the
   ranking (LLaMA-only 0.82 vs alt-text model 0.48 R@5). Retrieval with captions measures style match as much as
   knowledge. [style check; affects the R@5 numbers of Tracks B and C]
4. **Controlled for style, the knowledge loss is real and selective: names.** On style-free name-only queries,
   training on AI captions costs 15–21% of the model's above-chance ability to recognise named things, while
   common-object recognition is unchanged with Florence-2 captions (and drops less than names with LLaMA-3). The
   same query format gives the alt-text and Florence models identical common-noun scores, so the name gap is not a
   format artefact. [style check]
5. **A little original text helps; how much matters more than which.** Keeping 5% of the original captions at
   random recovers 26–56% of the name gap on style-free queries. In Track C, targeted selection (TAS) did no better
   than random selection at the same budget, and name anchoring added only a small gain. [style check, Track C]
6. **LLM fusion is not a safe fix.** Merging alt-text and AI caption with an LLM recovers part of the name gap but
   lowers common-concept recognition below the AI-caption-only model, and on alt-text and generic benchmarks it is
   dominated by random retention in every setup. [style check, Tracks B and C]
7. **AI captions help generic benchmarks.** With a BERT tower, Flickr/COCO zero-shot retrieval is higher with AI
   captions than with alt-text (e.g. Flickr R@5 0.63 vs 0.51 with LLaMA-3). A pretrained CLIP text tower is
   largely protected from all of these effects. [Tracks B and C]

## How to read the older tables

Tracks B and C report retrieval with alt-text queries (R@5, "recovery", matched-budget advantage). Those numbers
are correct, but after the style check they measure **closeness to alt-text style plus knowledge**, not knowledge
alone. Use them for comparisons between strategies trained on the same captioner (e.g. LLM fusion vs random
retention), and use the style check for any claim about lost knowledge.

## Limitations (one list for the paper)

- Scale: 100k training images, a frozen image tower, short training (650 steps); a pretrained text tower already
  knows most concepts.
- Names in the style-free test: 75 with at least 5 test images; rare nouns cannot be tested at the model level.
- Seeds: 3 in Tracks B and C, 2 in the style check.
- Automatic concept detection misses brands and over-detects phrases (hand check in Track A); automatic retention
  numbers are lower bounds.
- One Florence-2 loop on one image set for the generational test; person names excluded by design.
