# Freeing space in the Hugging Face store

The organisation has 100 GB of private storage. Most of it was used by training resume checkpoints: every
training run longer than 15 minutes uploaded a 1.3 GB `runs/<id>/ckpt.pt`, which was deleted when the run finished.
A deleted file stays in the repository's git history and keeps counting against the quota. Training no longer uploads mid-run checkpoints (`train.ckpt_every_min: 120`).

To get the space back, squash the history of the two stores. This keeps every current file (images, captions,
embeddings, results, ledger) exactly as it is and removes only old versions and deleted files. It cannot be undone,
but nothing in this project reads old history.

**Only run it when no notebook of anyone in the team is running against the store.**

Any notebook with the `HF_TOKEN` secret (Accelerator None is fine), one cell after the setup cell:

```python
from huggingface_hub import HfApi
import os
api = HfApi(token=os.environ["HF_TOKEN"])
for repo in ["gke-tas-lab/gke-artifacts", "gke-tas-lab/gke-pilot"]:
    info = api.dataset_info(repo, files_metadata=True)
    print(repo, f"current files: {sum(s.size or 0 for s in info.siblings) / 1e9:.1f} GB")
    api.super_squash_history(repo_id=repo, repo_type="dataset")
    print(repo, "history squashed")
```

The storage page (organisation settings, Storage) can take up to a day to show the freed space.
