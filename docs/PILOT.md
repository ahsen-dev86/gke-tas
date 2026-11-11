# The pilot: a litmus test before committing to the full study

The pilot runs the whole study at about 1/5 scale: 40,000 training images, 5,000 test images,
3 generations instead of 5, nine strategies, two seeds. It costs about **9 GPU-hours** (plan for 12) plus
2-3 hours of free CPU time, on one Kaggle account. At the end, `pilot-report` gives a verdict on nine
questions, each with a bar that was fixed before any result existed.

Notebook: `kaggle/pilot.ipynb`. Everything in it runs with the `pilot` profile (`configs/pilot.yaml`).

## What it answers

| # | Question | Why it matters | Stage |
| --- | --- | --- | --- |
| Q1 | Does a real recaptioner (LLaMA-3) drop named entities? | The premise of the whole paper | 0 |
| Q2 | Does one real round of recaptioning cost CLIP more on entities than on common objects? | Whether caption loss reaches the model at all | 1 |
| Q3 | What will the full study really cost? | Replaces the plan's guesses with measured speed | 2a |
| Q4 | Does our Generation-0 captioner behave like the real one, without inventing names? | Otherwise the curve measures hallucination | 2a |
| Q5 | Do our captions erode gradually over generations? | All-at-once or never means no curve to study | 2b |
| Q5b | Do forced prefixes keep the anchors? | Half of TAS depends on it | 2b |
| Q6 | Does our loop's erosion reach CLIP, beyond seed noise? | The diagnosis half of the paper | 3 |
| Q7 | Is there room for a fix better than random 5%? | If random 5% already fixes everything, TAS has nothing to add | 3 |
| Q8 | Any early sign that targeted selection beats random? | The paper's main claim (direction only) | 3 |
| Q9 | Does the lost-tail rule find enough lost concepts? | Otherwise R7 is just R4 | 3 |

**What it cannot tell you.** With 5,000 test images the tail is thin, so the pilot is not powered to
show that TAS beats random retention. Q8 will most likely say UNCLEAR, and that is not a reason to stop.
Only NEGATIVE (worse than random in every seed) is. Effect sizes will also differ at full scale.
The items added in the 11 November review (development split, near-duplicate checks, R13/R14 fusion, E6,
E7, the new benchmarks) are not in the code yet; the pilot tests the core design they build on.

## Before you start (once)

1. The pilot code must be on GitHub (`main`), because the notebook clones it.
2. Kaggle: Code -> New Notebook -> File -> **Import Notebook** -> `kaggle/pilot.ipynb`. Internet on,
   secrets `HF_TOKEN` and `GITHUB_TOKEN` ticked (see `docs/KAGGLE_SETUP.md`).
3. Nothing else: the pilot's store, `gke-tas-lab/gke-pilot`, is created on first use (your HF token needs
   write access to the `gke-tas-lab` org). The pilot never reads or writes the main store, and it uses
   Recap-DataComp-1B file 2, which the main study never uses, so pilot images can never leak into the
   main study's test set.

Each stage: uncomment its cell, then **Save Version -> Save & Run All**. Read `pilot-report` at the end of
the log (also saved as `pilot/report.md` in the pilot store) before starting the next stage.

## Stage 0: data, E0, simulation (Accelerator: None, ~2-3 h, no GPU quota)

```
a-urls, a-download, a-index, c-concepts, c-e0, c-sim, pilot-report
```

Then turn the images into a dataset: open the finished version -> Output -> **New Dataset**, name it
`gke-pilot-images` (private), and Add Input -> `gke-pilot-images` in the pilot notebook. Do not attach
the main `gke-images` dataset to this notebook: the code takes the first image folder it finds.

**Stop rule:** Q1 FAIL (the real recaptioner keeps more than 80% of entities) means the premise is weak.
Stop and discuss before spending GPU time.

## Stage 1: does real recaptioning reach CLIP? (GPU T4 x2, ~1-1.5 h)

```
b-embed --encoder clip, c-bench --encoder clip, b-gate, pilot-report
```

`b-gate` trains R0 (alt-text) and R1 (LLaMA-3 recaptions) in three text-encoder setups and picks one.
Q2 is the single most informative number in the pilot.

**Stop rule:** Q2 FAIL in every setup is a serious warning. Go on only if Q1 passed (our loop may still
erode more over generations), and treat Q6 as decisive.

## Stage 2a: cost and the Generation-0 captioner (GPU, ~1 h)

```
a-timing, a-loop with caption.n_generations=0 (Generation 0 only), a-gen0-check, pilot-report
```

**Stop rules:** Q4 FAIL: fix the captioner before the loop (if it keeps far more entities than the real
recaptioner, lower `caption.gen0.alt_fraction`, e.g. `--set caption.gen0.alt_fraction=0.7`, delete the
folder `captioners/florence_s0/gen0` in the pilot store (huggingface.co/datasets/gke-tas-lab/gke-pilot,
Files tab) and rerun Stage 2a with that setting; if it invents names, train it longer or with a
lower learning rate). Q3 FAIL: the full plan needs the scale-downs in the proposal's timing gate.

## Stage 2b: the web loop (GPU, ~2-3 h)

```
a-loop (rerun until "complete: 3 generations"), c-capmetrics --loop florence_s0, pilot-report
```

Also open `captions/florence_s0/gen1/anchored.parquet` in the pilot store and read 20 captions by eye
(Q5b's note).

**Stop rule:** Q5 FAIL means the loop loses everything at Generation 1 or nothing at all: discuss the
captioner set-up before Stage 3.

## Stage 3: the strategies (GPU, ~3-4 h)

```
b-batch --loop florence_s0 --inits gate --strategies R0,R1,R4,R5,R7,R8,R10,R11,R12 --seeds 0,1
c-stats, pilot-report
```

`--inits gate` uses the text encoder the gate chose in Stage 1. If the gate made no choice, name one
yourself (`--inits pretrained`) and write down why. The batch skips finished runs, so rerun it if the
session ends early.

## Reading the report

| Overall verdict | What it means | Next step |
| --- | --- | --- |
| GO | Every check passed | Commit to the full plan |
| GO WITH FIXES | The effect is there; some checks are WEAK or FAIL | Apply each check's note, then commit |
| GO FOR THE DIAGNOSIS, RETHINK TAS | Erosion is real, but targeted selection lost to random in every seed | Discuss before building the full grid around TAS |
| RETHINK | Erosion does not reach the model, from either recaptioner | The diagnosis has no effect to measure here: discuss the set-up (text encoder, training steps, data) |
| INCOMPLETE | A stage has not run yet | Run it |

All retrieval numbers are R@5 on alt-text queries. The **selective gap** is (R0 − R1 on images with
named entities) minus (R0 − R1 on images with only common objects): a style penalty that hits every image
equally cancels out, and what is left is the extra loss of specific knowledge. **Recovery** puts a fix
on a 0-1 scale: 0 = no better than R1, 1 = as good as R0.

## Rules

- **The bars are fixed** in `gke/analysis/pilot.py` (`BARS`). If one turns out to be wrong, change it with a
  written reason in this file, not quietly after seeing a result.
- **The pilot is not the paper.** Its numbers are never reported as results; it only decides whether and
  how to run the full study.
- **Storage:** everything lives on Kaggle and Hugging Face. The images take about 2.5 GB in the Kaggle
  dataset; nothing needs to be downloaded to a laptop. When the pilot is done, the `gke-pilot` store and the
  `gke-pilot-images` dataset can be deleted.
