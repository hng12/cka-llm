"""YAML configs with inheritance and command-line overrides.

A config may name parent files (relative to itself) under `inherit`; parents
are merged first, then the file's own keys. Dicts merge recursively; any other
value (including lists) replaces. Overrides use dotted keys with YAML values:

    load_config("configs/train/cka.yaml", ["optim.lr=1e-5", "losses.1.weight=0.5"])
"""

import copy
import hashlib
import json
from pathlib import Path

import yaml


def deep_merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in update.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text()) or {}
    parents = cfg.pop("inherit", [])
    merged: dict = {}
    for parent in [parents] if isinstance(parents, str) else parents:
        merged = deep_merge(merged, _load((path.parent / parent).resolve()))
    return deep_merge(merged, cfg)


def set_by_path(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node[int(k)] if isinstance(node, list) else node.setdefault(k, {})
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def load_config(path, overrides=()) -> dict:
    cfg = _load(Path(path).resolve())
    for o in overrides:
        key, _, value = o.partition("=")
        set_by_path(cfg, key, yaml.safe_load(value))
    return cfg


def resolve_ref(value, root: Path):
    """A config value that is a path to another YAML file is loaded in place."""
    if isinstance(value, str) and value.endswith((".yaml", ".yml")):
        return load_config(root / value)
    return value


def fingerprint(obj) -> str:
    """Short stable hash of a JSON-serialisable object (cache keys, run IDs)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]
