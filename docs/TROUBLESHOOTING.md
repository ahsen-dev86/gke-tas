# Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `Secret HF_TOKEN is missing` | Add-ons -> Secrets: add it and tick it for this notebook. In Save & Run All, secrets must be ticked before saving. |
| `401` / `403` from Hugging Face | Your token lacks write access to the `gke-tas-team` org, or you have not accepted the org invite. |
| `git clone` fails with 403 | `GITHUB_TOKEN` must be a fine-grained token with *Contents: Read* on `gke-tas`, and you must have accepted the collaborator invite. |
| `No image shards found` | Attach the `gke-images` dataset (Add Input). Member A right after downloading: the shards are in `/kaggle/working/gke/images/shards`. |
| `Artifact '...' is not in the store yet` | The step that produces it has not run; see docs/DATA_CONTRACTS.md for who makes it. |
| The run stopped with `time budget nearly used` | Normal. Run the same command again in a new version; it continues. |
| `worker(s) failed` | Read the log above the message. Finished units are kept; rerun the command. If it fails at the same place twice, post the log. |
| CUDA out of memory | Lower the batch size for that step, e.g. `--set caption.batch_size=32` or `--set train.batch_size=256`. Record it in a PR if it becomes permanent. |
| Only one GPU is used | Accelerator must be **GPU T4 x2**, not P100. The log line `gpus=2` confirms it. |
| `/kaggle/working` is full (20 GB) | Member A: delete `/kaggle/working/gke/images` after `gke-images` exists. Others: `!rm -rf /kaggle/working/gke/store/captioners` (they are in the store). |
| Two members' runs collide | They cannot: each member writes different paths, and the ledger has one file per run. |
| A result looks wrong | Every record has `git` and `config`: check both before rerunning. Rerun with a `--tag` so the old record is kept. |
