"""Store checks that need no GPU and no write token: python tests/test_store.py

1. HFRemote read path (file listing, single-file and folder download) against a small PUBLIC repo.
2. HFRemote.commit / delete build the right single commit (Hugging Face API mocked).
3. Store.commit with the folder backend: adds land, deletes vanish, locally and remotely.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gke.store import DirRemote, HFRemote, Store  # noqa: E402


def public_read():
    r = HFRemote.__new__(HFRemote)  # skip __init__ (it creates a repo, which needs a write token)
    from huggingface_hub import HfApi
    r.repo_id, r.token, r.api, r._cache, r._cache_t = "UCSC-VLAA/Recap-DataComp-1B", None, HfApi(), None, 0
    real = r.api.list_repo_files
    r.api.list_repo_files = lambda repo_id, repo_type: real(repo_id, repo_type="dataset")
    files = r.files("data/preview_data")
    assert files == ["data/preview_data/preview-00000-of-00001.parquet"], files
    with tempfile.TemporaryDirectory() as d:
        r.download("data/preview_data", Path(d))  # folder -> snapshot_download with allow_patterns
        got = sorted(p.relative_to(d).as_posix() for p in Path(d).rglob("*.parquet"))
        assert got == files, got
        assert not (Path(d) / "data" / "train_data").exists(), "folder download pulled too much"
    print("ok  HF read path: listing + folder download (only the requested folder)")


def mocked_commit():
    calls = []

    class FakeApi:
        def create_commit(self, repo_id, repo_type, operations, commit_message):
            calls.append([type(o).__name__ + ":" + o.path_in_repo for o in operations])

    r = HFRemote.__new__(HFRemote)
    r.repo_id, r.token, r.api, r._cache_t = "x/y", None, FakeApi(), 1e18
    r._cache = ["runs/a/ckpt.pt", "runs/a/old.txt", "other/z"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "runs/a").mkdir(parents=True)
        (d / "runs/a/per_concept.parquet").write_text("x")
        (d / "led.json").write_text("{}")
        r.commit([(d / "runs/a/per_concept.parquet", "runs/a/per_concept.parquet"), (d / "led.json", "results/l.json")],
                 ["runs/a/ckpt.pt"])
    assert len(calls) == 1, calls
    assert calls[0] == ["CommitOperationAdd:runs/a/per_concept.parquet", "CommitOperationAdd:results/l.json",
                        "CommitOperationDelete:runs/a/ckpt.pt"], calls
    print("ok  HF commit: 2 adds + 1 delete in one commit")


def dir_store_commit():
    from gke.config import load
    with tempfile.TemporaryDirectory() as d:
        import os
        os.environ["GKE_WORK"] = str(Path(d) / "work")
        os.environ.pop("GKE_NO_PUSH", None)
        cfg = load("smoke", [f"store.dir={Path(d, 'remote').as_posix()}"])
        s = Store(cfg)
        s.path("runs/r/ckpt.pt").write_text("ckpt")
        s.push("runs/r/ckpt.pt")
        s.path("runs/r/per_concept.parquet").write_text("pc")
        s.path("results/ledger/B/r.json").write_text("{}")
        s.commit(add=["runs/r/per_concept.parquet", "results/ledger/B/r.json"], delete=["runs/r/ckpt.pt"])
        rem = set(DirRemote(Path(d, "remote")).files())
        assert rem == {"runs/r/per_concept.parquet", "results/ledger/B/r.json"}, rem
        assert not s.path("runs/r/ckpt.pt").exists()
    print("ok  Store.commit (folder backend): adds uploaded, checkpoint deleted locally and remotely")


if __name__ == "__main__":
    mocked_commit()
    dir_store_commit()
    public_read()
    print("all store tests passed")
