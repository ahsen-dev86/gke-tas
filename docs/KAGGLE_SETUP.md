# One-time setup (each member, about 20 minutes)

## How the pieces fit

```
GitHub (private repo ahsen-dev86/gke-tas)   code; each notebook clones it at the start
Kaggle notebook (2x T4, Internet on)         runs `python -m gke ...`
Hugging Face dataset repo (private, team org) shared store: progress, captions, checkpoints, results
Kaggle Dataset "gke-images"                  the image shards (made once by member A, shared with B and C)
```

**Why Hugging Face and not Google Drive?** Kaggle cannot mount Google Drive. (It can be forced through
rclone and a service-account key, but that is fragile and puts a Google credential in every notebook.) A
private Hugging Face dataset repo works from Kaggle with one token, is versioned (every save is a commit you
can roll back), resumes interrupted uploads, and all three of us can read and write it. Kaggle itself also
keeps the outputs of every saved version (`/kaggle/working`), so there are two records of everything.

## 1. Accounts (once)

1. **GitHub:** accept the collaborator invite to `ahsen-dev86/gke-tas` (check your email or github.com/notifications).
2. **Kaggle:** verify your phone number (Settings -> Phone verification), otherwise GPUs and Internet are disabled.
3. **Hugging Face:** make an account at huggingface.co.
   - Ahsan: create the organization **gke-tas-team** (huggingface.co/organizations/new; free) and invite the
     other two with the **write** role. If that name is taken, pick another and change `store.repo_id` in
     `configs/base.yaml` (one PR).
   - Everyone: Settings -> Access Tokens -> **New token**, type *Fine-grained*, give it **write** access to
     repos in `gke-tas-team`. Copy it.
4. **GitHub token for Kaggle:** github.com -> Settings -> Developer settings -> Fine-grained tokens ->
   Generate. Repository access: *Only select repositories* -> `gke-tas`. Permissions: *Contents: Read-only*.
   Copy it. (Read-only is enough: Kaggle only clones; you push code from your laptop.)

## 2. Kaggle secrets (once per account)

In any notebook: **Add-ons -> Secrets -> Add secret**:

| Label | Value |
| --- | --- |
| `HF_TOKEN` | your Hugging Face token |
| `GITHUB_TOKEN` | your GitHub fine-grained token |
| `WANDB_API_KEY` | optional: wandb.ai key, if we want live dashboards too |

Secrets stay in your account. In each notebook, tick the secrets it may use (the switch next to each one).

## 3. Your notebook

1. Kaggle -> Code -> New Notebook -> File -> **Import Notebook** -> upload `kaggle/member_<you>.ipynb` from this repo.
2. Right panel: **Accelerator: GPU T4 x2**, **Internet: on**, **Persistence: Files only** (optional; keeps
   `/kaggle/working` between interactive sessions).
3. Add-ons -> Secrets: tick `HF_TOKEN` and `GITHUB_TOKEN`.
4. Members B and C (and A after the download): **Add Input -> Datasets -> gke-images** (it appears under
   "Shared with you" once A shares it).
5. Run the first cell (setup). It clones the repo, installs the pinned packages and prints the GPUs.
6. Run `!python -m gke smoke` once. It must end with `SMOKE TEST PASSED`. If it does not, stop and post the log.

## 4. Running long jobs (important)

- **Interactive sessions stop when you close the browser or after ~20 minutes idle.** For anything longer
  than a few minutes use **Save Version -> Save & Run All (Commit)**. That runs the whole notebook in the
  background for up to 12 hours, with the same GPUs and secrets, and keeps its outputs as a version.
- Every command stops on its own about 15 minutes before its time budget (`budget.hours`, default 11), saves
  and exits cleanly. If a session is killed anyway, at most the last `store.push_every_min` (20) minutes are lost.
- To continue: run the **same command** again (new version). It pulls its progress from the store and skips
  what is done. Commands never redo finished work, so rerunning is always safe.
- Kaggle gives each account about **30 GPU-hours a week**. Check the quota bar (top right of the editor)
  before a 12-hour run. CPU-only steps (downloads, E0, simulation, statistics) cost no GPU quota:
  set Accelerator to None for them.

## 5. Where results are recorded

| Record | Where | How to see it |
| --- | --- | --- |
| Every finished run (metrics + full config + git commit + GPU count) | store: `results/ledger/<member>/<run_id>.json` | `!python -m gke results` -> `results/all_results.csv` |
| Per-concept results of each training run | store: `runs/<run_id>/per_concept.parquet` | used by `c-stats` |
| What exists, per member | store | `!python -m gke status` |
| Full logs of each run | Kaggle: the version's log tab | Notebook -> Versions |
| Optional live dashboards | wandb.ai project `gke-tas` | only if `WANDB_API_KEY` is set |
| Browsing the store by hand | huggingface.co/datasets/gke-tas-team/gke-artifacts | Files tab; every save is a commit |

## 6. Changing code

Edit on your laptop, push to a branch, open a pull request, merge to `main`. The setup cell clones `main`
by default; set `GKE_REF` in the setup cell to a branch name or commit to run something else. Every record
stores the commit it ran, so results stay traceable.
