# Generational Knowledge Erosion + Tail-Aware Supervision (TAS)

Code for the study: what a vision-language model forgets when it is trained, generation after generation,
on AI-written captions, and whether Tail-Aware Supervision prevents it. The full research plan is the
proposal doc (ask Ahsan for the link); this repo is how the three of us run it on Kaggle.

**Start here:** [docs/KAGGLE_SETUP.md](docs/KAGGLE_SETUP.md) (one-time setup, 20 minutes), then your own page:

| Member | Owns | Page |
| --- | --- | --- |
| A | Data and the caption loop (Florence-2, SmolVLM) | [docs/MEMBER_A.md](docs/MEMBER_A.md) |
| B | Image embeddings, the 13 strategies, training, the encoder gate | [docs/MEMBER_B.md](docs/MEMBER_B.md) |
| C | Concepts, E0, simulation, evaluation, statistics | [docs/MEMBER_C.md](docs/MEMBER_C.md) |

**Before the full study:** the pilot, a 1/5-scale litmus test with a go / no-go report (~9 GPU-hours):
[docs/PILOT.md](docs/PILOT.md), notebook `kaggle/pilot.ipynb`.

**The main study (after the pilot):** [docs/MAIN_STUDY.md](docs/MAIN_STUDY.md): three independent tracks, notebooks `kaggle/member_A|B|C.ipynb`, profile `main`.

Data formats: [docs/DATA_CONTRACTS.md](docs/DATA_CONTRACTS.md).
Something broke: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## The five things to know

1. **Every command is `python -m gke <command>`**, run from a Kaggle notebook cell. `python -m gke --help` lists them.
2. **Nothing is lost when Kaggle disconnects.** Every long step saves progress to our shared Hugging Face
   store as it goes. Rerun the same command in a new session and it continues where it stopped.
3. **Both T4s are used automatically.** Caption passes and embedding split the work across the two GPUs;
   captioner fine-tuning uses DDP; training runs go two at a time.
4. **Every result is recorded.** Each finished run writes one record (metrics + full config + git commit) to
   `results/ledger/` in the store. `python -m gke results` collects them into one CSV;
   `python -m gke status` shows what everyone has finished.
5. **Run the smoke test first** in every new setup: `python -m gke smoke` (about 15 minutes on 2x T4).

## What has been tested

The full smoke test passed on CPU (Windows laptop, 18 Oct 2026) with real models and real data:
Recap-DataComp-1B URLs, Florence-2, SmolVLM-256M, CLIP ViT-B/32, SigLIP, BERT, Qwen2.5, spaCy, and the
Rendered SST2 and Flickr30K benchmarks. That covers every command, two simulated crashes (a caption pass
and a training run, each resumed after wiping the local folder), all 13 strategies, the encoder gate, and
statistics.

**Not testable on that laptop, so check it in the first Kaggle smoke run:** both T4s together
(DDP fine-tuning with torchrun and NCCL, and the two GPU workers), fp16 on CUDA, EasyOCR, and the Hugging
Face store backend. The local test used a folder in its place; the code path differs only in upload and
download calls. In the log, look for `gpus=2`, `worker 1/2 on GPU 1` and `DDP x2`.

## Layout

```
gke/            the package (one module per step; each file says who owns it at the top)
configs/        base.yaml = full-scale settings, smoke.yaml = tiny settings for the smoke test
kaggle/         ready-made notebooks, one per member
tests/          quick checks without a GPU: python tests/test_store.py, python tests/test_figures.py
docs/           setup, per-member guides, data contracts, troubleshooting
```
