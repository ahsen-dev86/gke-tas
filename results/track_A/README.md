# Track A results: Experiment 1, information loss in real recaptions

Recap-DataComp-1B, file `train-00100` (rows not used for any image in the study): 203,348 pairs of original web
alt-text and the dataset's LLaMA-3-based recaption. Run `c-e0 --rows 250000` on Kaggle CPU (30 min), commit
`b26a3d0`; the file has 203k usable rows. Experiment 4 (the generational test) will be added here when its run
finishes.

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
| `figures/`, `tables/` | outputs (PNG + PDF; CSV + Markdown) |
| `tables/e0_recaptions_handcheck_filled.csv` | the hand-check sheet with its columns filled in from the judgments |

## The hand check needs a human pass

The judgments in `data/handcheck_names.csv` and `data/handcheck_introduced.csv` were pre-filled by Claude from
the alt-text and recaption text (the sheet has no images or URLs). Before the numbers go in the paper, one of
us should read through both files (~15 minutes), correct any line, and rerun the script. Lines to look at
first: the "missed" names (did the detector really miss them?) and `rouge` (unclear without the image).

## Figures

| File | Shows | Takeaway |
| --- | --- | --- |
| `figA1_retention_by_frequency` | share of concept mentions kept, by how often the concept occurs | nouns seen once are kept 2.5% of the time, nouns seen ~500 times 36%; names stay low (3–13%) at every frequency |
| `figA2_retention_headline` | names and rare nouns kept: LLaMA-3 vs our Florence-2 loop, plus the hand-checked rate | both recaptioners keep few; the automatic measure understates LLaMA-3's real name retention (≈19%, not 6.6%) |
| `figA3_caption_style` | caption length and share of distinct word pairs | recaptions are 5× longer (49.5 vs 9.8 words) with a far smaller share of distinct bigrams (0.08 vs 0.66) |

## Tables

- `tableA1_e0_automatic`: the automatic measures over all 203k pairs.
- `tableA2_handcheck_names`: retention of names in the 100-row sample, automatic vs hand-checked, with 95% CIs.
- `tableA3_handcheck_introduced`: the 7 names the automatic measure called "introduced".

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
- Person names are excluded by design (privacy), so "names" here means places, organisations, brands, products,
  works and events.
