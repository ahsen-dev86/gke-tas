> **Superseded.** This page describes the pre-pilot plan. The main study is run as described in [MAIN_STUDY.md](MAIN_STUDY.md).

# Member B: embeddings, strategies, training

You turn captions into trained models: cache the frozen image embeddings once, then train a text encoder
for every (strategy, generation) and record the evaluation. You can start before A's loop exists by
using the external Generation 1 (`--loop llava`, the LLaMA-3 recaptions shipped with the dataset).
Notebook: `kaggle/member_B.ipynb`. Attach the `gke-images` dataset.

## Week 2: caches and the encoder gate

```
!python -m gke --member B b-embed --encoder clip     # ~30 min on 2 GPUs: 250k images, CLIP ViT-B/32 (OpenAI weights)
!python -m gke --member B b-gate                     # R0 and R1(llava) for 3 text towers, then the decision
```

`b-gate` trains 6 runs (two at a time) and writes:
- `analysis/encoder_gate.json`: which text tower is the main setup (`chosen_text_init`). Rule: CLIP's own
  tower unless its R0-R1 gap on entities is under 1 point; then BERT (text-only) if at least half the
  frequency bins are above chance; otherwise from scratch.
- `analysis/m_hat.json`: the learning floor m-hat that TAS uses. Look at it: if it is 1 or absurdly
  high, discuss with C before running TAS.

Put the chosen tower in `configs/base.yaml` (`train.text_init`) through a pull request.

While waiting for A, practise on the external generation:

```
!python -m gke --member B b-batch --loop llava --strategies R1,R4,R5,R7,R12
```

## Weeks 3-6: the main grid

As each generation of `florence_s0` lands (A posts in the chat):

```
!python -m gke --member B b-batch --loop florence_s0                 # all 13 strategies, gens 1,3,5 (R1: 1-5)
!python -m gke --member B b-batch --loop florence_s0 --seeds 1 --strategies R0,R1,R4,R7,R10,R11   # E4
```

`b-batch` skips runs already in the ledger and runs whatever captions exist, so run it again after each new
generation (or after a disconnect). Two runs at a time, one per GPU (`[queue] start on GPU 0/1` in the log).
Each run takes ~20-40 min on a T4 and is evaluated automatically (C's harness).

## Ablations and robustness

| Experiment | Command |
| --- | --- |
| A2 other text tower | `b-batch --loop florence_s0 --inits bert --strategies R0,R1,R4,R10` |
| A6 cap per concept | `--set tas.kappa=1 b-batch --strategies R10 --tag k1`, and `--set tas.kappa=1000 ... --tag kinf` |
| A6 naive tail score | `--set tas.naive=true b-batch --strategies R10 --tag naive` |
| Y1 SigLIP | `b-embed --encoder siglip`, then `--set train.encoder=siglip b-batch --strategies R0,R1,R4,R7,R10,R11` |
| E5 second trajectory | `b-batch --loop florence_s1 --strategies R1,R4,R10,R11 --gens 1,2,3` |
| X1 SmolVLM | `b-batch --loop smolvlm_s0 --strategies R1,R4,R10,R11 --gens 1,2,3` |

Not implemented yet (Tier 2, later): A3 (training both encoders on images) and RAM++ anchor verification.

## What a record contains

`results/ledger/B/<run_id>.json`: retrieval R@1/R@5 per query set (alt, template, aistyle) and slice
(all, entity, rare, number, text, common), zero-shot benchmarks, the alt-text words per image the strategy
used, TAS selection details (eligible concepts, cap, random fill), minutes, git commit and full config.
