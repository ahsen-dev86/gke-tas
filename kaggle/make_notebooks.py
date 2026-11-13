"""Builds kaggle/member_{A,B,C}.ipynb and kaggle/pilot.ipynb. Run after editing: python kaggle/make_notebooks.py"""
import json
from pathlib import Path

SETUP = '''# ===== Setup: run this cell first in every session =====
MEMBER = "{m}"            # your letter
PROFILE = "{profile}"       # base = the real study; pilot = the litmus test (docs/PILOT.md)
GKE_REF = "main"          # branch, tag or commit of the code to run
REPO = "ahsen-dev86/gke-tas"

import os, subprocess, sys
from kaggle_secrets import UserSecretsClient
sec = UserSecretsClient()
try:
    os.environ["HF_TOKEN"] = sec.get_secret("HF_TOKEN")
except Exception:
    print("No HF_TOKEN secret: fine for the smoke test, but real runs need it (docs/KAGGLE_SETUP.md)")
os.environ["GKE_MEMBER"] = MEMBER
os.environ["GKE_PROFILE"] = PROFILE
CODE = "/tmp/gke-tas"  # outside /kaggle/working, so the clone is never saved into notebook outputs
subprocess.run(["rm", "-rf", CODE])  # fresh clone every time: always the latest GKE_REF
gh = sec.get_secret("GITHUB_TOKEN")
subprocess.run(["git", "clone", "-q", f"https://x-access-token:{{gh}}@github.com/{{REPO}}.git", CODE], check=True)
subprocess.run(["git", "-C", CODE, "remote", "set-url", "origin", f"https://github.com/{{REPO}}.git"], check=True)
subprocess.run(["git", "-C", CODE, "checkout", "-q", GKE_REF], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{{CODE}}/requirements.txt"{extra}], check=True)
subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)  # model name first: spaCy reads the first word as the model
os.chdir(CODE)
print(subprocess.run(["git", "log", "-1", "--format=code: %h %s"], capture_output=True, text=True).stdout)
import torch
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or "none")'''

CELLS = {
    "A": [
        ("md", "# Member A: data and the caption loop\nGuide: `docs/MEMBER_A.md`. For anything longer than a few "
               "minutes use **Save Version -> Save & Run All**. Uncomment the step you are on, then save."),
        ("code", "!python -m gke status"),
        ("md", "## One-time check (any new setup): must end with SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke --only A"),
        ("md", "## Week 1: Generation 0 (Accelerator: None)"),
        ("code", "# !python -m gke a-urls\n# !python -m gke a-download\n# !python -m gke a-index\n"
                 "# !python -m gke c-concepts   # only if member C has not run it yet"),
        ("md", "## Week 2: gates (GPU T4 x2)"),
        ("code", "# !python -m gke a-timing\n# !python -m gke a-loop          # first run trains the Generation-0 captioner\n"
                 "# !python -m gke a-gen0-check"),
        ("md", "## Weeks 3-5: the loop. Run again and again until it says `complete: 5 generations`"),
        ("code", "# !python -m gke a-loop"),
        ("md", "## Later: E5 second trajectory, X1 SmolVLM"),
        ("code", "# !python -m gke --set caption.loop_name=florence_s1 --set caption.loop_seed=1 --set caption.n_generations=3 a-loop\n"
                 "# !python -m gke --set caption.family=smolvlm --set caption.loop_name=smolvlm_s0 --set caption.image_subset=100000 --set caption.n_generations=3 a-loop"),
        ("code", "!python -m gke results"),
    ],
    "B": [
        ("md", "# Member B: embeddings, strategies, training\nGuide: `docs/MEMBER_B.md`. Attach the `gke-images` "
               "dataset. Use **Save Version -> Save & Run All** for long steps."),
        ("code", "!python -m gke status"),
        ("md", "## One-time check: must end with SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke --only B   # needs A's smoke data: run the full `smoke` if unsure"),
        ("md", "## Week 2: caches and the encoder gate"),
        ("code", "# !python -m gke b-embed --encoder clip\n# !python -m gke b-gate\n"
                 "# !python -m gke b-batch --loop llava --strategies R1,R4,R5,R7,R12   # practice while A's loop runs"),
        ("md", "## Weeks 3-6: main grid (rerun after each new generation), then second seeds"),
        ("code", "# !python -m gke b-batch --loop florence_s0\n"
                 "# !python -m gke b-batch --loop florence_s0 --seeds 1 --strategies R0,R1,R4,R7,R10,R11"),
        ("md", "## Ablations and robustness (see docs/MEMBER_B.md for the full list)"),
        ("code", "# !python -m gke b-batch --loop florence_s0 --inits bert --strategies R0,R1,R4,R10\n"
                 "# !python -m gke --set tas.kappa=1 b-batch --loop florence_s0 --strategies R10 --tag k1\n"
                 "# !python -m gke b-embed --encoder siglip\n"
                 "# !python -m gke --set train.encoder=siglip b-batch --loop florence_s0 --strategies R0,R1,R4,R7,R10,R11"),
        ("code", "!python -m gke results"),
    ],
    "C": [
        ("md", "# Member C: concepts, evaluation, analysis\nGuide: `docs/MEMBER_C.md`. CPU steps: Accelerator None. "
               "GPU steps: T4 x2 and attach `gke-images`."),
        ("code", "!python -m gke status"),
        ("md", "## One-time check: must end with SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke"),
        ("md", "## Week 1 (CPU)"),
        ("code", "# !python -m gke c-e0\n# !python -m gke c-sim\n# !python -m gke c-concepts   # once meta.parquet exists"),
        ("md", "## Week 2 (GPU T4 x2): before B's main grid"),
        ("code", "# !python -m gke c-bench --encoder clip\n# !python -m gke c-rewrite\n# !python -m gke c-ocr\n"
                 "# !python -m gke c-handcheck"),
        ("md", "## Every week"),
        ("code", "# !python -m gke c-capmetrics --loop florence_s0\n# !python -m gke c-stats"),
        ("code", "!python -m gke results"),
    ],
    "P": [
        ("md", "# Pilot: the litmus test\nGuide: `docs/PILOT.md`. Everything here runs with the `pilot` profile "
               "(set in the setup cell): its own images, its own store (`gke-tas-lab/gke-pilot`), about 1/5 of the "
               "study.\n\n**Import this notebook twice:** `gke-pilot-data` (Accelerator None, Stage 0 only) and "
               "`gke-pilot` (GPU T4 x2, Stages 1-3, with Add Input -> Notebooks -> `gke-pilot-data`). "
               "Uncomment **only** one stage at a time, then **Save Version -> Save & Run All**. "
               "Read `pilot-report` at the end of the log after each stage."),
        ("code", "!python -m gke status"),
        ("md", "## Stage 0: in `gke-pilot-data` only (Accelerator: None, no GPU quota, ~2-3 h)\n"
               "Never run this in the GPU notebook: a fresh session would download all the images again. "
               "Its output (the images) is what `gke-pilot` attaches, so keep the version."),
        ("code", "# !python -m gke a-urls\n# !python -m gke a-download\n# !python -m gke a-index\n"
                 "# !python -m gke c-concepts\n# !python -m gke c-e0\n# !python -m gke c-sim\n# !python -m gke pilot-report"),
        ("md", "## Stage 1: in `gke-pilot` (GPU T4 x2, ~1-1.5 h): does one real round of recaptioning reach CLIP?\n"
               "Check the GPU quota bar first (the pilot uses ~9-12 of ~30 weekly hours). "
               "The log should show `gpus=2` near the top."),
        ("code", "# !python -m gke b-embed --encoder clip\n# !python -m gke c-bench --encoder clip\n"
                 "# !python -m gke b-gate\n# !python -m gke pilot-report"),
        ("md", "## Test run (GPU, ~30 min): stages 2a, 2b and 3 on tiny data in a throwaway store. "
               "Run it alone first; it must end with PILOT SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke --only P\n"),
        ("md", "## Stage 2a (GPU, ~1 h): cost and the Generation-0 captioner. Read Q3 and Q4 before going on"),
        ("code", "# !python -m gke a-timing\n# !python -m gke --set caption.n_generations=0 a-loop   # Generation 0 only\n"
                 "# !python -m gke a-gen0-check\n# !python -m gke pilot-report"),
        ("md", "## Stage 2b (GPU, ~3 h): the web loop, 3 generations. Rerun until it says `complete: 3 generations`"),
        ("code", "# !python -m gke a-loop\n# !python -m gke c-capmetrics --loop florence_s0\n# !python -m gke pilot-report"),
        ("md", "## Stage 3 (GPU, ~5-6 h): the strategies on the BERT tower, two seeds. Rerun if the session ends early"),
        ("code", "# !python -m gke b-batch --loop florence_s0 --inits bert --strategies R0,R1,R4,R5,R7,R8,R10,R11,R12 --seeds 0,1\n"
                 "# !python -m gke c-stats\n# !python -m gke pilot-report"),
        ("code", "!python -m gke results"),
    ],
}


def cell(kind, src):
    lines = src.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


for m, cells in CELLS.items():
    extra = ', "easyocr"' if m == "C" else ""
    profile = "pilot" if m == "P" else "base"
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
          "cells": [cell("code", SETUP.format(m=m, extra=extra, profile=profile))] + [cell(k, s) for k, s in cells]}
    out = Path(__file__).parent / ("pilot.ipynb" if m == "P" else f"member_{m}.ipynb")
    out.write_text(json.dumps(nb, indent=1))
    print("wrote", out)
