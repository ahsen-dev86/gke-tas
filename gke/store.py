"""The shared artifact store: a local mirror plus a remote copy that survives session loss.

Every artifact has a relative path such as `captions/florence_s0/gen2/plain.parquet`.
Locally it lives under <work>/store/<path>. The remote is a private Hugging Face
dataset repo (backend `hf`), a plain folder (`dir`, for local tests) or nothing (`none`).

    store.pull(path)   -> local Path, downloading it if only the remote has it (None if nowhere)
    store.push(path)   -> upload a file or a whole folder now
    store.maybe_push(path) -> upload only if `push_every_min` minutes have passed since the last one
"""
import os
import shutil
import time
from pathlib import Path

from gke.env import secret, work_dir
from gke.log import log


def _retry(fn, what, tries=6):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network errors, HF rate limits, commit races
            if i == tries - 1:
                raise
            wait = min(300, 10 * 2 ** i)
            log(f"[store] {what} failed ({type(e).__name__}: {str(e)[:120]}); retry in {wait}s")
            time.sleep(wait)


class DirRemote:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def files(self, prefix=""):
        base = self.root / prefix if prefix else self.root
        if base.is_file():
            return [prefix]
        if not base.exists():
            return []
        return [str(p.relative_to(self.root)).replace("\\", "/") for p in base.rglob("*") if p.is_file()]

    def download(self, rel, dest_root: Path):
        src = self.root / rel
        dst = dest_root / rel
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.tmp"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def delete(self, rel):
        p = self.root / rel
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)

    def upload(self, local: Path, rel):
        dst = self.root / rel
        if local.is_dir():
            shutil.copytree(local, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.tmp", ".cache"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, dst)


class HFRemote:
    def __init__(self, repo_id: str, token: str):
        from huggingface_hub import HfApi
        self.repo_id, self.token = repo_id, token
        self.api = HfApi(token=token)
        _retry(lambda: self.api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True),
               "create_repo")
        self._cache, self._cache_t = None, 0

    def files(self, prefix=""):
        if self._cache is None or time.time() - self._cache_t > 60:
            self._cache = _retry(lambda: self.api.list_repo_files(self.repo_id, repo_type="dataset"),
                                 "list files")
            self._cache_t = time.time()
        if not prefix:
            return list(self._cache)
        return [f for f in self._cache if f == prefix or f.startswith(prefix.rstrip("/") + "/")]

    def download(self, rel, dest_root: Path):
        from huggingface_hub import hf_hub_download, snapshot_download
        if rel in self.files(rel):
            _retry(lambda: hf_hub_download(self.repo_id, rel, repo_type="dataset", token=self.token,
                                           local_dir=dest_root), f"download {rel}")
        else:
            _retry(lambda: snapshot_download(self.repo_id, repo_type="dataset", token=self.token,
                                             local_dir=dest_root, allow_patterns=[rel.rstrip("/") + "/**"]),
                   f"download {rel}/")

    def delete(self, rel):
        files = self.files(rel)
        if not files:
            return
        from huggingface_hub import CommitOperationDelete
        ops = [CommitOperationDelete(path_in_repo=f) for f in files]
        _retry(lambda: self.api.create_commit(self.repo_id, repo_type="dataset", operations=ops,
                                              commit_message=f"delete {rel}"), f"delete {rel}")
        self._cache = None

    def upload(self, local: Path, rel):
        msg = f"{rel} ({time.strftime('%Y-%m-%d %H:%M')})"
        if local.is_dir():
            _retry(lambda: self.api.upload_folder(repo_id=self.repo_id, repo_type="dataset", folder_path=local,
                                                  path_in_repo=rel, commit_message=msg,
                                                  ignore_patterns=["*.tmp", ".cache/**"]), f"upload {rel}/")
        else:
            _retry(lambda: self.api.upload_file(repo_id=self.repo_id, repo_type="dataset", path_or_fileobj=local,
                                                path_in_repo=rel, commit_message=msg), f"upload {rel}")
        self._cache = None


class Store:
    def __init__(self, cfg):
        self.root = work_dir() / "store"
        self.root.mkdir(parents=True, exist_ok=True)
        self.push_every = float(cfg.store.push_every_min) * 60
        self._last_push = {}
        b = cfg.store.backend
        if b == "hf":
            self.remote = HFRemote(cfg.store.repo_id, secret("HF_TOKEN", required=True))
        elif b == "dir":
            self.remote = DirRemote(Path(cfg.store.dir))
        else:
            self.remote = None

    def path(self, rel) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def remote_files(self, prefix=""):
        return self.remote.files(prefix) if self.remote else []

    def exists(self, rel) -> bool:
        return (self.root / rel).exists() or bool(self.remote_files(rel))

    def pull(self, rel, required=False):
        """Make `rel` (file or folder) available locally; merges remote files into a local folder."""
        local = self.root / rel
        if self.remote and self.remote_files(rel):
            have = local.exists() and (local.is_file() or any(local.rglob("*")))
            if not have or local.is_dir():
                self.remote.download(rel, self.root)
        if local.exists():
            return local
        if required:
            raise FileNotFoundError(f"Artifact '{rel}' is not in the store yet. Has the step that "
                                    f"produces it been run? (see docs/DATA_CONTRACTS.md)")
        return None

    def push(self, rel):
        local = self.root / rel
        if os.environ.get("GKE_NO_PUSH") == "1":  # GPU worker: the parent process pushes
            return
        if self.remote and local.exists():
            self.remote.upload(local, rel)
            self._last_push[rel] = time.time()

    def delete(self, rel):
        """Remove an artifact locally and in the remote (used for superseded checkpoints)."""
        if os.environ.get("GKE_NO_PUSH") == "1":
            return
        local = self.root / rel
        shutil.rmtree(local, ignore_errors=True) if local.is_dir() else local.unlink(missing_ok=True)
        if self.remote:
            self.remote.delete(rel)

    def maybe_push(self, rel):
        if time.time() - self._last_push.get(rel, 0) >= self.push_every:
            self.push(rel)
