# Data contracts: every file in the shared store

Paths are relative to the store (Hugging Face dataset repo `store.repo_id`, mirrored locally in
`/kaggle/working/gke/store`). Producer = the only member who writes it.

| Path | Producer | Contents |
| --- | --- | --- |
| `data/gen0/candidates.parquet` | A | key, url, domain, alt, llava, sha256 |
| `data/gen0/meta.parquet` | A | key, url, domain, alt, llava, sha256, shard, offset, size, split (train/test/spare) |
| `data/gen0/concepts.parquet` | C (or A) | key, ents (lower-case), ents_surface, nouns (lemmas), has_number |
| `data/gen0/vocab.parquet` | C (or A) | concept (`e:...`/`n:...`), kind, f0, n_domains, real, rare |
| `data/gen0/anchors.parquet` | C (or A) | key, anchors (list, <= 4), prefix (`"Badshahi Mosque, Lahore:"`, empty if none) |
| `data/gen0/ocr_test.parquet` | C | key, ocr_words, ocr_text (held-out images only) |
| `captions/<loop>/gen<k>/plain.parquet` | A | key, caption (training images only) |
| `captions/<loop>/gen<k>/anchored.parquet` | A | key, caption, prefix (images with anchors only) |
| `captions/<loop>/gen0/check.parquet` | A | Generation-0 captioner on held-out images (validation) |
| `captioners/<loop>/gen<k>/` | A | captioner weights (fp16); only `caption.keep_captioner_gens` are kept |
| `derived/<loop>/gen<k>/concept_counts.parquet` | B (shared code) | concept, fk |
| `emb/<encoder>/{train,test}.npy` + `_keys.parquet` | B | frozen image embeddings, float16, L2-normalised |
| `bench/<encoder>/<name>.npz` | C | benchmark image embeddings + labels/captions |
| `eval/queries/aistyle_test.parquet` | C | key, query, kept_all_entities |
| `runs/<run_id>/per_concept.parquet` | B | concept, kind, f0, n_test, hit@1, hit@5, bin |
| `results/ledger/<member>/<run_id>.json` | everyone | one record per finished run |
| `analysis/*.json, *.csv` | B (gate, m_hat), C (rest) | decisions and paper tables |
| `handcheck/*.csv` | C, A | sheets to fill in by hand |

Loop names: `florence_s0` (main), `florence_s1` (second trajectory, E5), `smolvlm_s0` (X1),
`florence_500k` (S1), `llava` (the external Generation 1 from Recap-DataComp-1B; read-only, no files).

Run ids: `<loop>__g<gen>__<strategy>__<encoder>-<text_init>__s<seed>[__<tag>]`. R0 always uses loop `gen0`.

Images are **not** in the store: they live in the team's Kaggle Dataset (WebDataset tar shards plus the
img2dataset parquet/json files). `meta.parquet` says where each image is (shard + byte offset).
