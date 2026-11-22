"""Sweeps: a spec (configs/sweeps/*.yaml) expanded into controlled training runs.

A spec names train configs ("methods"), a grid of relative weights, seeds,
overrides shared by every run, and the evaluations to run on each. A method's
regulariser weight is relative_weight x unit_weight, where unit_weight puts
methods on a common scale (scripts/measure_losses.py), so the same relative
weight means the same strength for every method. scripts/sweep.py submits a
spec; scripts/compare_sweep.py summarises its results.
"""

import copy

import yaml

from ckallm.config import load_config, set_by_path
from ckallm.experiments import to_yaml
from ckallm.paths import ROOT


def load_spec(path) -> dict:
    return yaml.safe_load((ROOT / path).read_text())


METHOD_KEYS = ["losses", "teacher", "weighting", "model.adapter", "run_name", "seed"]


def expand(spec: dict, seeds=None, only=None) -> list[dict]:
    """One {name, config, overrides, cfg, method, relative_weight} per run."""
    only = [o.split(":") for o in only or []]
    runs = []
    for seed in seeds if seeds is not None else spec["seeds"]:
        for method, m in spec["methods"].items():
            grid = spec["relative_weights"] if "weight_key" in m else [None]
            for rel in grid:
                if only and not any(o[0] == method and (len(o) == 1 or float(o[1]) == rel) for o in only):
                    continue
                name = f"{spec['name']}-{method}" + (f"-c{rel:g}" if rel is not None else "") + f"-s{seed}"
                overrides = {**spec.get("common", {}), "run_name": name, "seed": seed}
                if rel is not None:
                    overrides[m["weight_key"]] = float(f"{rel * m['unit_weight']:.2g}")
                args = [f"{k}={to_yaml(v)}" for k, v in overrides.items()]
                cfg = load_config(ROOT / m["config"], args)
                runs.append({"name": name, "config": m["config"], "overrides": args, "cfg": cfg,
                             "method": method, "relative_weight": rel, "seed": seed})
    return runs


def check_controlled(runs: list[dict], allowed=()) -> None:
    """Raise unless runs differ only in method keys and seed."""
    def stripped(cfg):
        cfg = copy.deepcopy(cfg)
        for key in [*METHOD_KEYS, *allowed]:
            set_by_path(cfg, key, None)
        return cfg

    ref = stripped(runs[0]["cfg"])
    for run in runs[1:]:
        other = stripped(run["cfg"])
        if other != ref:
            diff = sorted(k for k in set(ref) | set(other) if ref.get(k) != other.get(k))
            raise SystemExit(f"{run['name']} differs from {runs[0]['name']} in {diff}, not just the method; "
                             f"fix the configs or list the keys under allow_differences:")
