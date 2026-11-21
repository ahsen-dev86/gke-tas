# Manuscript revision run (reviewer items B1-B4)

One Kaggle session (GPU T4 x2) after the usual setup cell. Every step skips work already in the store, so if the
session runs out of time, run the same cell again and it continues.

| Step | Reviewer item | Runs | About |
| --- | --- | --- | --- |
| `r-revision --step dedup` | B4: train/test near duplicates | none | 1 min |
| `r-revision --step reeval` | B4: name-only AUC without near duplicates, kept towers | none (14 towers) | 20 min |
| Florence-2, BERT: R3 R5 R5b R8 R10 R11 R12, seeds 0-2 | B1: style-free test for every strategy | 21 | 3 h |
| Florence-2 and LLaMA-3, BERT: R0 R1 R4 R13 seed 2; LLaMA R5 R12 seeds 0-2 | B3: third seed; B1 for LLaMA | 13 | 2 h |
| CLIP pretrained text tower: R0 R1 R4 R13, both captioners, seeds 0-2 | B2: does the loss hold with a pretrained text tower? | 21 | 2.5 h |
| SigLIP + BERT: R0 R1 R4 R13, both captioners, seeds 0-2 | B2: a second image tower | 21 | 3 h |
| `r-revision --step export` | everything above in one zip | none | 3 min |

All runs use the style check's settings (tag `sty`: alt, template, LLaMA-style and Florence-style queries,
concepts with at least 5 test images) and also report the name-only AUC without near-duplicate test images
(`AUC_dedup`). No text towers are kept (the per-concept tables are enough), so the store does not grow by more
than a few MB.

## The cell

Add it after the setup cell (comment out other session cells), then **Save Version -> Save & Run All**. Output:
`revision_results.zip` in the Output tab. The cell stops starting new work after 10.5 h, so the zip is always
written before Kaggle's 12-hour limit.

```python
import os, signal, subprocess, time
DEADLINE = time.time() + 10.5 * 3600
G = ["python", "-m", "gke", "--set", "train.keep_ckpt=false",
     "--set", "eval.query_sets=[alt,template,llava,florence]", "--set", "eval.min_concept_images=5"]
SIG = ["--set", "train.encoder=siglip"]
B = lambda loop, init, strategies, seeds, extra=(): G + list(extra) + [
    "b-batch", "--loop", loop, "--inits", init, "--strategies", strategies, "--seeds", seeds, "--tag", "sty"]
STEPS = [
    ["python", "-m", "gke", "r-revision", "--step", "dedup"],
    ["python", "-m", "gke", "r-revision", "--step", "reeval"],
    B("florence_main", "bert", "R3,R5,R5b,R8,R10,R11,R12", "0,1,2"),
    B("florence_main", "bert", "R0,R1,R4,R13", "2"),
    B("llava", "bert", "R1,R4,R13", "2"),
    B("llava", "bert", "R5,R12", "0,1,2"),
    B("florence_main", "pretrained", "R0,R1,R4,R13", "0,1,2"),
    B("llava", "pretrained", "R1,R4,R13", "0,1,2"),
    B("florence_main", "bert", "R0,R1,R4,R13", "0,1,2", SIG),
    B("llava", "bert", "R1,R4,R13", "0,1,2", SIG),
]
for cmd in STEPS:
    left = DEADLINE - time.time()
    if left < 20 * 60:
        print("== out of time: run this cell again in a new session to continue ==")
        break
    print("\n==", " ".join(cmd[3:]), flush=True)
    p = subprocess.Popen(cmd, start_new_session=True)
    try:
        p.wait(timeout=left)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM); time.sleep(30)
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        print("== stopped at the time limit: run this cell again to continue ==")
        break
subprocess.run(["python", "-m", "gke", "r-revision", "--step", "export"])
```

`python -m gke status` at the end of a session shows how many runs are done; a full pass is 76 runs.
