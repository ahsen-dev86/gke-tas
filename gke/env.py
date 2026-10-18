"""Where we are running (Kaggle or local), paths, secrets, GPUs, git version."""
import os
import subprocess
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def on_kaggle() -> bool:
    return Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def is_background_run() -> bool:
    """True inside 'Save Version -> Run All' (keeps running after the browser closes)."""
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch"


def work_dir() -> Path:
    if os.environ.get("GKE_WORK"):
        p = Path(os.environ["GKE_WORK"])
    elif on_kaggle():
        p = Path("/kaggle/working/gke")
    else:
        p = REPO_ROOT / "work"
    p.mkdir(parents=True, exist_ok=True)
    return p


def input_dir() -> Path:
    return Path("/kaggle/input") if on_kaggle() else REPO_ROOT / "inputs"


@lru_cache(None)
def secret(name: str, required: bool = False):
    """Environment variable first, then Kaggle Secrets (Add-ons -> Secrets)."""
    val = os.environ.get(name)
    if not val and on_kaggle():
        try:
            from kaggle_secrets import UserSecretsClient
            val = UserSecretsClient().get_secret(name)
        except Exception:
            val = None
    if required and not val:
        raise RuntimeError(
            f"Secret {name} is missing. On Kaggle: Add-ons -> Secrets -> add {name} and tick it "
            f"for this notebook. Locally: set the {name} environment variable.")
    return val


def n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def member() -> str:
    return os.environ.get("GKE_MEMBER", "X")


@lru_cache(None)
def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"
