> **Superseded.** This page describes the pre-pilot plan. The main study is run as described in [MAIN_STUDY.md](MAIN_STUDY.md).

# Member A: data and the caption loop

You make Generation 0 and then run the web loop: a captioner learns from alt-text, rewrites every
training caption, and learns from its own output, five times. Everything else in the study reads your files.
Notebook: `kaggle/member_A.ipynb`.

## Week 1: Generation 0 (CPU only, no GPU quota)

Set **Accelerator: None**, Internet on, and run as **Save & Run All**:

```
!python -m gke --member A a-urls       # ~5 min: reads 2 parquet files (~560k rows), filters, keeps 450k URLs
!python -m gke --member A a-download   # ~1-3 h: img2dataset, 4 processes x 64 threads, 512 px, tar shards
!python -m gke --member A a-index      # ~10 min: finds each image in its shard, splits 230k train / 20k test
```

Expect ~55% of URLs to download. `a-index` warns if fewer than 230k training images remain; above ~150k the
study still works (set `data.n_train` lower), otherwise add a third parquet file (`--set data.parquet_files=[0,1,2]`)
and rerun all three steps.

**Then share the images** (the shards are ~12 GB and live only in this version's output):
1. Open the finished version -> **Output** -> **New Dataset**. Name it `gke-images`, keep it **private**.
2. Dataset -> Settings -> Sharing -> add B and C as collaborators.
3. In your own notebook: Add Input -> `gke-images`. From now on the code finds the shards there
   (`/kaggle/input/gke-images/...`), so you can delete `/kaggle/working/gke/images` to free space.
4. Tell the team that `meta.parquet` is in the store. C (or you) then runs `c-concepts` (CPU, ~10 min);
   the loop needs its anchors.

## Week 2: gates (GPU T4 x2)

```
!python -m gke --member A a-timing                 # ~30 min. Prints hours per generation and the decision
!python -m gke --member A a-loop                   # trains the Generation-0 captioner (first step of the loop)
!python -m gke --member A a-gen0-check             # validates it on 2,000 held-out images
```

- **Timing gate:** apply what `a-timing` prints. For example, if it says to fine-tune on a 100k subset, put
  `caption.finetune.subset: 100000` in `configs/base.yaml` through a pull request, so it is recorded.
- **Generation-0 check:** compare `entity_retention` with `e0_target_entity_retention` (C's E0 number, the
  real LLaMA-3 recaptioner). If ours keeps far more entities than the real one, lower
  `caption.gen0.alt_fraction` (e.g. 0.7) and retrain Generation 0. If `invented_entity_rate` is high
  (above ~0.2), our captioner invents names: fix it before the loop (more epochs, lower lr). Fill in
  the hand-check sheet `handcheck/gen0_captions_florence_s0.csv` (200 rows, y/n), with C's help.
- **Forced prefixes:** look at a few rows of `captions/florence_s0/gen1/anchored.parquet` once it exists. If the
  continuations are nonsense, tell B: TAS then switches to fusion (R12-style), which needs no generation.

## Weeks 3-5: the main loop

```
!python -m gke --member A a-loop
```

Run this as Save & Run All, again and again, until it prints `loop florence_s0 complete: 5 generations`.
Each run does as many steps as fit (one generation is ~4 h: plain pass, anchored pass, fine-tune)
and stops cleanly. Post in the chat when each generation's captions land: B is waiting for them.

Both GPUs are used: caption passes give each GPU half the shards; fine-tuning runs DDP over both
(`torchrun --nproc_per_node=2`). Check the log for `worker 0/2 on GPU 0` and `worker 1/2 on GPU 1`.

## Later

| Experiment | Command |
| --- | --- |
| E5 second trajectory | `!python -m gke --member A --set caption.loop_name=florence_s1 --set caption.loop_seed=1 --set caption.n_generations=3 a-loop` |
| X1 SmolVLM | `!python -m gke --member A --set caption.family=smolvlm --set caption.loop_name=smolvlm_s0 --set caption.image_subset=100000 --set caption.n_generations=3 a-loop` |
| S1 500k scale | download more images first (talk to the team), then `--set caption.loop_name=florence_500k --set caption.n_generations=3` |

Disk: `/kaggle/working` holds at most 20 GB. Captioners are kept only for `caption.keep_captioner_gens`
and their training checkpoints are deleted once a generation is done, so the loop stays well under that.
