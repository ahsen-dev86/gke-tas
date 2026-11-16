# The main study: who does what

The plan is the "Revised plan (after pilot)" tab of the proposal. This page is how three people run it on
Kaggle without waiting on each other. It replaces `WORK_SPLIT.md` and the old `MEMBER_*.md` pages, which
describe the pre-pilot plan.

The work is split **by experiment**, not by pipeline stage: each track runs its own experiment end to end,
from captions to statistics. Everything goes through the shared store (`gke-tas-lab/gke-artifacts`), so
whatever one person produces, the others' commands find and skip instead of redoing.

| Track | Who | Experiment | Notebook | GPU hours (approx.) |
| --- | --- | --- | --- | --- |
| A | Ahsan (ahsandev86) | Exp 1 information loss; Exp 4 generational test | `kaggle/member_A.ipynb` | 3-6 |
| B | Annas Nadeem | Exp 2 downstream cost of a real recaptioner (LLaMA-3), CLIP + SigLIP | `kaggle/member_B.ipynb` | 13-15 |
| C | Usman (herodark) | the images; Exp 3 the preservation strategy (Florence, one round) | `kaggle/member_C.ipynb` | 15-17 |

## The one shared input: the images

Every track except Exp 1 needs the same ~110,000 images, and they must be downloaded once (dead links change
over time, so separate downloads would give different datasets). **Track C's first step (C1) downloads
them on Google Colab** (Kaggle ends sessions that fetch thousands of web images) and pushes them to the shared
store. Every Kaggle notebook then pulls them from the store by itself: nothing to attach or share, and nothing
goes to anyone's laptop.

So that nobody idles, the other two tracks start with work that needs no images:

- Track A starts with Exp 1, which reads only text (Recap-DataComp-1B's own captions).
- Track B starts with the fusion captions and the benchmarks, which need only the URL/caption list
  (`a-urls`, two minutes, which B can run itself).

By the time A and B finish those sessions, C1 is done. If it is not, A and B are not blocked: their
image-free sessions are real work, and nothing else in A or B needs anything from C.

## Before anything: accounts (each person, once)

1. Kaggle account, phone-verified (for GPU), Internet on in notebook settings.
2. Kaggle secrets (Add-ons -> Secrets): `HF_TOKEN` (a Hugging Face token with **write** access to the
   `gke-tas-lab` organisation; ask Ahsan to add you to it) and `GITHUB_TOKEN` (read access to
   `ahsen-dev86/gke-tas`; ask Ahsan to add you as a collaborator). See `KAGGLE_SETUP.md`.
3. Import your notebook (`kaggle/member_<letter>.ipynb`) into Kaggle. The setup cell already says
   `PROFILE = "main"`.
4. Run your track's smoke test first (session A0, B0 or C0). It takes 20-25 minutes, uses tiny data in a
   throwaway store, and must end with `TRACK <X> SMOKE TEST PASSED`. If it fails, send the last 40 lines of the
   log to the group before running anything long.

How to run a session: uncomment only that session's lines, then **Save Version -> Save & Run All (Commit)**.
Never rely on the interactive editor for anything longer than a few minutes. Every long step saves its
progress: if a session ends early, run the same cell again and it continues.

## Track A (Ahsan): information loss and the generational test

| Session | Accelerator | Needs | What |
| --- | --- | --- | --- |
| A0 | GPU | nothing | `smoke --only MA` |
| A1 | None | nothing | `c-e0 --rows 250000`: retention of names and rare nouns in 250,000 real LLaMA-3 recaptions, retention by frequency group, introduced names. Writes `analysis/e0.json`, `analysis/e0_bins.csv` and a 100-row hand-check sheet `handcheck/e0_recaptions.csv` |
| hand check | - | A1 | Download the sheet from the Output tab and fill its three columns (~1 hour). Upload it back to the store under `handcheck/` or keep it with the paper notes |
| A2 | GPU | images | The generational sensitivity test: a 3-generation loop on 20,000 images with a 10x stronger captioner fine-tune (`gen_lr`), then `c-capmetrics`. The log prints entity retention per generation |
| A3 | GPU | images | Optional control: the same loop at the pilot's gentle learning rate (`gen_base`) |

**Decision after A2:** if entity retention falls across generations under the stronger fine-tune, the
generational analysis becomes a real secondary result (and B or C can train CLIP on those captions later).
If it stays flat, report that loss happens in the first round and then stabilises.

## Track B (Annas): the downstream cost of a real recaptioner

| Session | Accelerator | Needs | What |
| --- | --- | --- | --- |
| B0 | GPU | nothing | `smoke --only MB` |
| B1 | GPU | nothing | `a-urls` (skipped if it exists), `b-fuse --loop llava` (the R13 fusion baseline on the LLaMA-3 captions), `c-bench` for CLIP and SigLIP (Flickr, COCO, Rendered SST2, Let-It-Wag!) |
| B2 | GPU | images | Embeddings for both image towers, then training: LLaMA-3 recaptions with BERT and pretrained text towers, strategies R0, R1, R2, R4, R5, R12, R13, seeds 0-2; SigLIP with BERT on R0, R1, R4, R13; then `c-stats`. About 10 GPU hours: rerun the cell until `b-batch` says 0 runs left |

This answers RQ2 (does the loss reach the model, selectively?) with a real recaptioner, the BERT-vs-pretrained
contrast, and RQ4's encoder robustness (SigLIP).

## Track C (Usman): the images and the preservation strategy

C1 runs on Google Colab with `kaggle/colab_images.ipynb` (add `HF_TOKEN` and `GITHUB_TOKEN` under the key
icon, then Runtime -> Run all, ~1-2 h, keep the tab open). Everything else runs in one Kaggle notebook,
**`gke-main`** (GPU T4 x2), imported from `kaggle/member_C.ipynb`.

| Session | Notebook | Needs | What |
| --- | --- | --- | --- |
| C0 | gke-main | nothing | `smoke --only MC` |
| C1 | Colab | nothing | `a-urls`, `a-download` (pushes the images to the store), `a-index`, `c-concepts`. **Do this first**, then tell the group |
| C2 | gke-main | images | Embeddings, benchmarks, then the caption round: base captions, the Generation-0 captioner, plain and anchored Generation-1 captions (`a-loop`), `a-gen0-check`, `c-capmetrics`, and the fusion captions (`b-fuse --loop florence_main`). About 7 h: overnight |
| C3 | gke-main | C2 | The strategies on the BERT tower, seeds 0-2: R0, R1, R2, R3, R4, R5, R5b (random retention at five rates), R8 (anchoring), R10 (targeted + anchoring), R11 (random + anchoring), R12, R13. Then `c-stats`, which writes `analysis/matched_budget.csv`. About 8 h: rerun until done |

This answers RQ3: does anchoring plus retention beat retention alone, anchoring alone, mixing and LLM fusion
**at the same amount of original text**? The random-retention rates R1-R3-R4-R5-R5b-R0 trace how much a given
number of original words recovers; `matched_budget.csv` compares every other strategy to that curve at its
own budget (`adv_...` columns: above zero = better than keeping that much original text at random).

## Final analysis (anyone, any time)

`c-stats` reads every training run in the store, whoever made it, and rewrites `analysis/recovery.csv`,
`analysis/comparisons.csv` and `analysis/matched_budget.csv`. Run it after your own batch; the last run of it
has everyone's numbers. `python -m gke results` lists every record.

## Rules that keep the tracks independent

- Only run your own track's commands. If a command from another track would help you, ask first: it is
  probably already running somewhere.
- Shared outputs are skipped when they exist (`a-urls`, `b-embed`, `c-bench`, the R0 baseline runs). If two
  people happen to make the same one at the same time, both copies are identical; nothing breaks.
- Never delete anything in the store by hand.
- Code changes go through Ahsan (GitHub). Every notebook clones the latest `main` at the start of each session,
  so a fix reaches everyone on their next run.

## Timeline (each track at its own pace)

| Week | A | B | C |
| --- | --- | --- | --- |
| 1 | A0, A1, hand check | B0, B1 | C0, C1, share images, C2 |
| 2 | A2 (A3 optional) | B2 (1-2 sessions) | C3 (1-2 sessions) |
| 3 | writing: Exp 1 and 4 | writing: Exp 2 | writing: Exp 3 |

GPU quota: about 30 hours per person per week, so each track fits in its owner's quota.
