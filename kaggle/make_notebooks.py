"""Builds kaggle/member_{A,B,C}.ipynb and kaggle/pilot.ipynb. Run after editing: python kaggle/make_notebooks.py"""
import json
from pathlib import Path

SETUP = '''# ===== Setup: run this cell first in every session =====
MEMBER = "{m}"            # your letter
PROFILE = "{profile}"       # main = the study (docs/MAIN_STUDY.md); pilot = the litmus test (docs/PILOT.md)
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
        ("md", "# Track A (Ahsan): information loss and the generational test\nGuide: `docs/MAIN_STUDY.md`. "
               "Uncomment one session at a time, then **Save Version -> Save & Run All**."),
        ("code", "!python -m gke status"),
        ("md", "## A0 (GPU T4 x2, ~20 min, once): must end with TRACK A SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke --only MA"),
        ("md", "## A1 (Accelerator None, ~1 h): Experiment 1 on 250,000 real LLaMA-3 recaptions. Needs nothing "
               "from anyone. Then download `handcheck/e0_recaptions.csv` from the Output tab and fill it in (~1 h)"),
        ("code", "# !python -m gke c-e0 --rows 250000"),
        ("md", "## A2 (GPU T4 x2, ~3 h): the generational sensitivity test (stronger captioner fine-tune, 20k images). "
               "Needs the images in the store (Track C's Colab download puts them there; nothing to attach)"),
        ("code", "# !python -m gke --set caption.loop_name=gen_lr --set caption.finetune.lr=2.0e-5 --set caption.n_generations=3 "
                 "--set caption.image_subset=20000 --set \"caption.keep_captioner_gens=[0,3]\" a-loop\n"
                 "# !python -m gke c-capmetrics --loop gen_lr"),
        ("md", "## A3 (optional, GPU, ~3 h): the same loop at the pilot's gentle learning rate, as a matched control"),
        ("code", "# !python -m gke --set caption.loop_name=gen_base --set caption.finetune.lr=2.0e-6 --set caption.n_generations=3 "
                 "--set caption.image_subset=20000 --set \"caption.keep_captioner_gens=[0,3]\" a-loop\n"
                 "# !python -m gke c-capmetrics --loop gen_base"),
        ("code", "!python -m gke results"),
    ],
    "B": [
        ("md", "# Track B (Annas): downstream cost of a real recaptioner (LLaMA-3), CLIP and SigLIP\n"
               "Guide: `docs/MAIN_STUDY.md`. Uncomment one session at a time, then **Save Version -> Save & Run All**."),
        ("code", "!python -m gke status"),
        ("md", "## B0 (GPU T4 x2, ~25 min, once): must end with TRACK B SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke --only MB"),
        ("md", "## B1 (GPU T4 x2, ~3 h): fusion captions and benchmarks. Needs no images: start any time"),
        ("code", "# !python -m gke a-urls        # skipped if the candidates file already exists\n"
                 "# !python -m gke b-fuse --loop llava\n"
                 "# !python -m gke c-bench --encoder clip\n# !python -m gke c-bench --encoder siglip"),
        ("md", "## B2 (GPU T4 x2, ~10 h, rerun until done): training. Needs the images in the store (Track C's Colab download; nothing to attach)"),
        ("code", "# !python -m gke b-embed --encoder clip\n# !python -m gke b-embed --encoder siglip\n"
                 "# !python -m gke b-batch --loop llava --inits bert,pretrained --strategies R0,R1,R2,R4,R5,R12,R13 --seeds 0,1,2\n"
                 "# !python -m gke --set train.encoder=siglip b-batch --loop llava --inits bert --strategies R0,R1,R4,R13 --seeds 0,1,2\n"
                 "# !python -m gke c-stats"),
        ("code", "!python -m gke results"),
    ],
    "C": [
        ("md", "# Track C (Usman): the images, and the preservation strategy\nGuide: `docs/MAIN_STUDY.md`. "
               "C1 (the images) runs on Google Colab: `kaggle/colab_images.ipynb`. This notebook (GPU T4 x2) is for C0, C2, C3."),
        ("code", "!python -m gke status"),
        ("md", "## C0 (GPU T4 x2, ~25 min, once): must end with TRACK C SMOKE TEST PASSED"),
        ("code", "# !python -m gke smoke --only MC"),
        ("md", "## C1: the images, on Google Colab (`kaggle/colab_images.ipynb`, ~1-2 h). Kaggle ends sessions "
               "that download web images, so this step is not run here. Do it FIRST: the other tracks need it"),
        ("md", "## C2 (in `gke-main`, GPU T4 x2, ~7 h overnight): one round of captions, plain and anchored, "
               "and the fusion captions. The images are pulled from the store (nothing to attach)"),
        ("code", "# !python -m gke b-embed --encoder clip\n# !python -m gke c-bench --encoder clip\n"
                 "# !python -m gke a-loop\n# !python -m gke a-gen0-check\n"
                 "# !python -m gke c-capmetrics --loop florence_main\n# !python -m gke b-fuse --loop florence_main"),
        ("md", "## C3 (GPU T4 x2, ~8 h, rerun until done): the strategies, three seeds"),
        ("code", "# !python -m gke b-batch --loop florence_main --inits bert "
                 "--strategies R0,R1,R2,R3,R4,R5,R5b,R8,R10,R11,R12,R13 --seeds 0,1,2\n# !python -m gke c-stats"),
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


COLAB_SETUP = '''# ===== Colab: the image download (Track C, step C1) =====
# Kaggle ends CPU sessions that fetch ~10,000 web images, so the images are downloaded here and pushed to the
# shared store (Hugging Face). Every Kaggle notebook then pulls them from the store by itself.
# Once: the key icon in the left bar -> add HF_TOKEN and GITHUB_TOKEN, and switch on "Notebook access".
# Runtime type: CPU is enough. Keep this tab open until the last cell prints its result (~1-2 h).
import os, subprocess, sys
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["GKE_PROFILE"] = "main"
os.environ["GKE_MEMBER"] = "C"
REPO = "ahsen-dev86/gke-tas"
CODE = "/content/gke-tas"
subprocess.run(["rm", "-rf", CODE])
gh = userdata.get("GITHUB_TOKEN")
subprocess.run(["git", "clone", "-q", f"https://x-access-token:{gh}@github.com/{REPO}.git", CODE], check=True)
subprocess.run(["git", "-C", CODE, "remote", "set-url", "origin", f"https://github.com/{REPO}.git"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{CODE}/requirements.txt"], check=True)
subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
os.chdir(CODE)
print(subprocess.run(["git", "log", "-1", "--format=code: %h %s"], capture_output=True, text=True).stdout)'''

COLAB_RUN = ("!python -m gke a-urls\n"
             "!python -m gke --set data.push_images=true --set data.img2dataset.processes=2 a-download\n"
             "!python -m gke a-index\n"
             "!python -m gke c-concepts\n"
             "!python -m gke status")

for m, cells in CELLS.items():
    extra = ""
    profile = "pilot" if m == "P" else "main"
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
          "cells": [cell("code", SETUP.format(m=m, extra=extra, profile=profile))] + [cell(k, s) for k, s in cells]}
    out = Path(__file__).parent / ("pilot.ipynb" if m == "P" else f"member_{m}.ipynb")
    out.write_text(json.dumps(nb, indent=1))
    print("wrote", out)

colab = {"nbformat": 4, "nbformat_minor": 5,
         "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                      "language_info": {"name": "python"}},
         "cells": [cell("code", COLAB_SETUP),
                   cell("md", "## Run (Runtime -> Run all). Ends with `data/gen0/meta.parquet yes` and "
                              "`concepts.parquet yes` in the status table"),
                   cell("code", COLAB_RUN)]}
(Path(__file__).parent / "colab_images.ipynb").write_text(json.dumps(colab, indent=1))
print("wrote colab_images.ipynb")
