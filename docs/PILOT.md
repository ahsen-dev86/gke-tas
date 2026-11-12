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
2. Accounts and tokens as in `docs/KAGGLE_SETUP.md` sections 1-2: Kaggle phone verification, a Hugging Face
   token with **Write** access, a GitHub fine-grained token (Contents: read-only on `gke-tas`), and the
   Kaggle secrets `HF_TOKEN` and `GITHUB_TOKEN`.
3. Import `kaggle/pilot.ipynb` **twice** (Code -> New Notebook -> File -> Import Notebook), as two notebooks:

   | Notebook | Settings | Runs |
   | --- | --- | --- |
   | `gke-pilot-data` | Accelerator **None**, Internet on, both secrets on | Stage 0 only (makes the images) |
   | `gke-pilot` | Accelerator **GPU T4 x2**, Internet on, both secrets on, Add Input -> Notebooks -> `gke-pilot-data` | Stages 1-3 |

   The GPU notebook reads the data notebook's output directly, so no Kaggle Dataset is needed. Attach
   nothing else to it: the code takes the first image folder it finds.
4. Nothing else: the pilot's store, `gke-tas-lab/gke-pilot`, is created on first use (your HF token needs
   write access to the `gke-tas-lab` org). The pilot never reads or writes the main store, and it uses
   Recap-DataComp-1B file 2, which the main study never uses, so pilot images can never leak into the
   main study's test set.

Each stage: uncomment **only** its cell (re-comment the previous one), then **Save Version -> Save & Run
All**. Read `pilot-report` at the end of the log (also saved as `pilot/report.md` in the pilot store,
huggingface.co/datasets/gke-tas-lab/gke-pilot) before starting the next stage. Never uncomment Stage 0 in
the GPU notebook: a fresh session would download all the images again.

## Stage 0: data, E0, simulation (`gke-pilot-data`, Accelerator: None, ~2-3 h, no GPU quota)

```
a-urls, a-download, a-index, c-concepts, c-e0, c-sim, pilot-report
```

Run the setup cell by hand first: it should print `code: <commit> ...` and `GPUs: none`. The images stay
in this version's output (about 2.5 GB), which the GPU notebook attaches; don't delete the version.

**Stop rule:** Q1 FAIL (the real recaptioner keeps more than 80% of entities) means the premise is weak.
Stop and discuss before spending GPU time.

## Stage 1: does real recaptioning reach CLIP? (`gke-pilot`, GPU T4 x2, ~1-1.5 h)

Check the GPU quota bar (top right of the editor) first: the pilot uses about 9-12 of the ~30 weekly hours.
The log should show `gpus=2` near the top; if not, the accelerator is not set.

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

## Stage 3: the strategies (GPU, ~5-6 h)

```
b-batch --loop florence_s0 --inits bert --strategies R0,R1,R4,R5,R7,R8,R10,R11,R12 --seeds 0,1
c-stats, pilot-report
```

Stage 3 uses the BERT text tower, not the gate's pick. In Stage 1 the pretrained CLIP tower lost no more
on entities than on common objects (selective gap -0.1 pts), so it leaves nothing for a strategy to
recover; BERT showed +1.7 pts. BERT runs take ~9-10 min each, so this stage is ~5-6 h. The report's
Q6-Q8 read whichever tower Stage 3 trained. The batch skips finished runs, so rerun it if the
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
- **Storage:** everything lives on Kaggle and Hugging Face. The images take about 2.5 GB in the
  `gke-pilot-data` notebook's output; nothing needs to be downloaded to a laptop. When the pilot is done,
  the `gke-pilot` store and the `gke-pilot-data` notebook can be deleted.
