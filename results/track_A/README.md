# Track A results: Experiment 1 (information loss) and Experiment 4 (generations)

Recap-DataComp-1B, file `train-00100` (rows not used for any image in the study): 203,348 pairs of original web
alt-text and the dataset's LLaMA-3-based recaption. Run `c-e0 --rows 250000` on Kaggle CPU (30 min), commit
`b26a3d0`; the file has 203k usable rows.

Experiment 4: a 3-generation Florence-2 loop on 20,000 of the study's training images, where each generation's
captioner is fine-tuned on the previous generation's own captions; run twice, with a strong (lr 2e-5) and a gentle
(lr 2e-6) fine-tune. Kaggle 2x T4, ~2.5 h per arm, commit `b26a3d0`.

Regenerate everything (seconds, CPU):

```
python results/track_A/make_figures.py
```

## Folder

| Path | What |
| --- | --- |
| `data/e0.json`, `data/e0_bins.csv` | `c-e0` outputs from the store (`analysis/`) |
| `data/e0_recaptions.csv` | the 100-row hand-check sample as exported (`handcheck/`) |
| `data/handcheck_names.csv` | one line per name in the sample: real name or not, kept or not, flagged by the detector or missed |
| `data/handcheck_introduced.csv` | verdicts on the names the recaption added |
| `data/exp4_capmetrics.csv` | Exp 4 caption metrics per arm, generation and mode (from the store's ledger, `results/all_results.csv`) |
| `data/exp4_finetune_loss.csv` | Exp 4 captioning loss during each generation's fine-tune (parsed from the run log) |
| `figures/`, `tables/` | outputs (PNG + PDF; CSV + Markdown) |
| `tables/e0_recaptions_handcheck_filled.csv` | the hand-check sheet with its columns filled in from the judgments |

## How the hand check was done

The judgments in `data/handcheck_names.csv` and `data/handcheck_introduced.csv` were drafted by Claude from the
alt-text and recaption text (the sheet has no images or URLs), then reviewed and approved line by line by
Ahsan on 19 November 2026 with no changes. `rouge` stays "unclear" because it cannot be judged without the image.

## Figures

| File | Shows | Takeaway |
| --- | --- | --- |
| `figA1_retention_by_frequency` | share of concept mentions kept, by how often the concept occurs | nouns seen once are kept 2.5% of the time, nouns seen ~500 times 36%; names stay low (3–13%) at every frequency |
| `figA2_retention_headline` | names and rare nouns kept: LLaMA-3 vs our Florence-2 loop, plus the hand-checked rate | both recaptioners keep few; the automatic measure understates LLaMA-3's real name retention (≈19%, not 6.6%) |
| `figA3_caption_style` | caption length and share of distinct word pairs | recaptions are 5× longer (49.5 vs 9.8 words) with a far smaller share of distinct bigrams (0.08 vs 0.66) |
| `figA4_generations_retention` | names and rare nouns kept, generations 1–3, both arms, plain and anchored | flat: names 14.1 → 13.9% (strong) and 14.2 → 13.7% (gentle); anchored names 98.8% in every generation (the two anchored lines coincide) |
| `figA5_generations_vocab_length` | caption vocabulary (relative to Gen 1) and mean length per generation | plain captions barely change (vocabulary −2 to −4%, length ~9.1 words); anchored captions shrink: vocabulary −12 to −14%, length 8.0 → 7.0 words |

## Tables

- `tableA1_e0_automatic`: the automatic measures over all 203k pairs.
- `tableA2_handcheck_names`: retention of names in the 100-row sample, automatic vs hand-checked, with 95% CIs.
- `tableA3_handcheck_introduced`: the 7 names the automatic measure called "introduced".
- `tableA4_generations`: Exp 4 retention, vocabulary, length and distinct-2 per arm, generation and mode.
- `tableA5_finetune_loss`: Exp 4 fine-tune loss at step 1 and at the end, per generation.

## Main findings (for the write-up)

1. **Real recaptioning drops most names and rare nouns.** Automatic measure over 203k pairs: 6.6% of names and
   2.7% of rare nouns survive. The hand check puts real name retention at about **19% (95% CI 12–29%)**, so the
   true loss is roughly **80% of names**, still large.
2. **The rarer the concept, the more likely it is lost** (figA1): from 2.5% kept for nouns seen once to 36% for
   nouns seen ~500 times. This is the long-tail pattern the study is about.
3. **Our simulated recaptioner (Florence-2, Track C) loses less than the real one** on the same automatic
   measure (14% vs 6.6% of names; 7.6% vs 2.7% of rare nouns), so Track C's downstream losses are, if anything,
   conservative.
4. **Recaptions are longer and more uniform:** 5× the words, a much smaller share of distinct word pairs.
5. **Exp 4: the loss does not compound across generations.** Name and rare-noun retention stay flat over three
   generations of self-training, with the pilot's fine-tune strength and with one 10× stronger. The information
   is lost in the first rewrite; later generations copy it.
6. **Why: a captioner reproduces its own output almost perfectly.** Fine-tuning on its own previous captions
   starts at a loss of ~0.2 (vs ~1.8 on alt-text), so the update changes little (tableA5). Recursive recaptioning
   of a fixed image set converges to a fixed point instead of drifting further.
7. **Anchored captions do drift a little:** across generations they keep their names (98.8%) but the description
   around them shortens (8.0 → 7.0 words) and their vocabulary shrinks by 12–14%, while plain captions stay
   stable. A small generational effect, on the anchored captions only.

## Caveats

- **The automatic name measure is biased low.** In the hand-checked sample, 30% of the items the detector flags
  as names are not names (product descriptions, fragments), it misses 41% of the real names (mostly brands), and
  8 names that the recaption kept were counted as lost because the flagged phrase carried extra words
  ("opi the color to watch nlz21" vs "OPI"). Report the automatic numbers as a lower bound next to the
  hand-checked rate. The same measure is used for Track C, so the Florence vs LLaMA-3 comparison is like for like.
- **The introduced-name rate (52.8%) is not reported.** Of the 7 such names in the sample, 2 are not names, 2
  are correct or plausible, 1 is unclear and 2 are clear brand hallucinations that contradict the alt-text
  (Hikvision → "DREAMBOX", Karbonn → "Nokia"). Seven cases are too few for a rate; mention them as examples.
- **Distinct-bigram share falls with text length**, so part of the 0.66 → 0.08 drop is because recaptions are
  longer. Present it with the length, not as a pure diversity measure.
- The top noun-frequency bin (1,024+ occurrences, n = 6,930) drops to 22%; it holds very generic nouns and
  few mentions. Not discussed.
- Exp 4 measures captions only; no CLIP model was trained on later generations. Anchored captions cover the
  4,138 images with names to anchor, so their vocabulary is not comparable in absolute size to the plain set.
- Exp 4 is one loop on one image set: "no compounding" holds for a captioner re-trained on its own captions of the
  same images, not for a web where new models train on a mix of sources.
- Person names are excluded by design (privacy), so "names" here means places, organisations, brands, products,
  works and events.
