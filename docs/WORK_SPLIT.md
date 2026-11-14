> **Superseded.** This page describes the pre-pilot plan. The main study is run as described in [MAIN_STUDY.md](MAIN_STUDY.md).

# Who does what

The work is split by pipeline layer, so each member owns one stage and depends on the others only through
**files in the shared store**, never through someone's schedule. Each of you can start in week 1.

| | Member A: data + caption loop | Member B: training | Member C: analysis + evaluation |
| --- | --- | --- | --- |
| Week 1 | Download images (CPU), build `meta.parquet`, share the images Kaggle Dataset | Read the code; run the smoke test; wait for `meta.parquet` | E0 pilot, simulation (CPU); `c-concepts` once `meta.parquet` exists |
| Week 2 | Timing gate; Generation-0 captioner; `a-gen0-check` | Embedding caches; **encoder gate** on the LLaMA-3 captions (no need to wait for A) | Benchmarks; AI-style queries; OCR slice; anchor hand-check sheet |
| Weeks 3-5 | The Florence-2 loop, generations 1-5 | All 13 strategies at generations 1, 3, 5 as A's captions land | Caption-side metrics per generation; first statistics |
| Weeks 6-8 | Second loop trajectory (E5) | Second seeds (E4), A2, A6 ablations | Recovery table, comparisons, figures; Tier-1 checkpoint |
| Weeks 9-13 | SmolVLM loop (X1), 500k scale captions (S1) | SigLIP (Y1), full CLIP (A3), S1 training | Writing results sections; figures |

## The only hand-offs

```
A: a-urls -> a-download -> a-index  ==>  data/gen0/meta.parquet  (+ images Kaggle Dataset)
C: c-concepts (needs meta)          ==>  data/gen0/concepts|vocab|anchors.parquet
A: a-loop (needs anchors)           ==>  captions/<loop>/gen<k>/plain|anchored.parquet
B: b-batch (needs captions)         ==>  results/ledger/B/*.json  +  runs/<id>/per_concept.parquet
C: c-stats (needs B's runs)         ==>  analysis/recovery.csv, analysis/comparisons.csv
B: b-gate (week 2)                  ==>  analysis/m_hat.json, analysis/encoder_gate.json  (TAS reads m_hat)
```

`c-concepts` is quick (minutes, CPU). If C is not around when A needs anchors, **A can run it**; the code is
shared and the output is identical whoever runs it.

## Rules that keep us independent

- Never edit another member's files in the store; write only your own. The ledger is per member.
- Change code on a branch and open a pull request; do not push to `main` while someone is mid-run.
  Kaggle notebooks pin the commit they run, so a long run is never changed under you.
- Changing a setting that affects results? Put it in `configs/base.yaml` in a PR, not only `--set`,
  so the other two run with the same value. Every record stores the full config anyway.
- Post in the team chat when you finish a hand-off file (meta, anchors, a generation's captions).
