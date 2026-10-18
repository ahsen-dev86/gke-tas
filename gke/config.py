"""Config = configs/base.yaml, overlaid by configs/<profile>.yaml, overlaid by --set key=value."""
import copy
import hashlib
import json
from pathlib import Path

import yaml

from gke.env import REPO_ROOT


class Cfg(dict):
    """A dict with attribute access: cfg.train.steps."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _merge(a, b):
    """Deep merge. A dict containing `_replace: true` replaces the base section instead of merging."""
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: copy.deepcopy(vv) for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _wrap(d):
    return Cfg({k: _wrap(v) if isinstance(v, dict) else v for k, v in d.items()})


def load(profile: str = None, overrides=()) -> Cfg:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text())
    if profile and profile != "base":
        cfg = _merge(cfg, yaml.safe_load((REPO_ROOT / "configs" / f"{profile}.yaml").read_text()))
    for item in overrides or ():
        key, _, raw = item.partition("=")
        val = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    cfg["profile"] = profile or "base"
    return _wrap(cfg)


def short_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def to_plain(cfg) -> dict:
    return json.loads(json.dumps(cfg, default=str))


def save(cfg, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(to_plain(cfg), sort_keys=False))
