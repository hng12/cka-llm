"""Staged experiments: a manifest (configs/experiments/*.yaml) expanded into
controlled training runs, with each stage's hyperparameter choices recorded in
the manifest itself.

A manifest names the arms ("methods": train config + where its regulariser
weight lives + its reference weight lambda_ref), overrides shared by every run,
the provisional values, and the stages. Each stage is a small grid:

    stages:
      noise_floor: {methods: [cka, sft], seeds: [0, 1, 2]}
      lr:          {methods: [cka, sft], lr: [1.5e-5, 3.0e-5, 6.0e-5]}
      lambda:      {methods: [cka, cka_mid, mse], c: [0.03, 0.1, 0.3, 1, 3], needs: [lr]}
      final:       {methods: [sft, cka, cka_mid, mse], seeds: [0, 1, 2], needs: [lr, c]}

A grid axis left out takes the selected value (`selected:`, filled in after
the stage that decides it) or else the provisional one; `needs:` lists the
selections a stage cannot run without. The regulariser weight of a run is
c x lambda_ref of its arm (scripts/calibrate_lambda.py), so equal c means equal
gradient scale across arms, and every regularised arm gets the same grid.

Run names depend only on the configuration (arm, learning rate, c, seed),
never on the stage, so a run shared by two stages (e.g. the provisional CKA
run in the noise floor and the learning-rate sweep) is trained once.
"""

import copy
import json

import yaml

from ckallm.config import load_config, set_by_path
from ckallm.paths import ROOT

# data.anchor: an anchor's own data stream (configs/train/cka_pt.yaml); data.train stays controlled.
METHOD_KEYS = ["losses", "teacher", "weighting", "model.adapter", "data.anchor", "run_name", "seed"]


def to_yaml(value) -> str:
    """A --set value that YAML reads back as the same object. (json.dumps(3e-05) is
    "3e-05", which YAML 1.1 reads as a string; YAML's own dump writes 3.0e-05.)"""
    text = yaml.safe_dump(value, default_flow_style=True, width=10**9).strip()
    return text[:-3].strip() if text.endswith("...") else text


def load_manifest(path) -> dict:
    return yaml.safe_load((ROOT / path).read_text())


def run_name(prefix: str, method: str, lr: float, c: float | None, seed: int) -> str:
    return f"{prefix}-{method}-lr{lr:g}" + ("" if c is None else f"-c{c:g}") + f"-s{seed}"


def _choice(manifest: dict, key: str, method: str | None = None):
    """Selected value if made, else provisional; per-arm dicts for c."""
    for source in ("selected", "provisional"):
        value = (manifest.get(source) or {}).get(key)
        if isinstance(value, dict):
            value = value.get(method)
        if value is not None:
            return value, source
    return None, None


def stage_runs(manifest: dict, stage: str, seeds=None, only=None) -> list[dict]:
    """Every run of one stage: {name, method, lr, c, weight, seed, config, overrides, cfg}."""
    spec = manifest["stages"][stage]
    selected = manifest.get("selected") or {}
    for need in spec.get("needs", []):   # selected.<need>: one value, or one per arm
        value = selected.get(need)
        missing = [m for m in spec["methods"]
                   if (need != "c" or "weight_key" in manifest["methods"][m])
                   and (value.get(m) if isinstance(value, dict) else value) is None]
        if missing:
            raise SystemExit(f"stage {stage!r} needs selected.{need} ({', '.join(missing)}) in the manifest, "
                             f"decided by an earlier stage")
    runs = []
    for seed in seeds if seeds is not None else spec.get("seeds", [0]):
        for method in spec["methods"]:
            if only and method not in only:
                continue
            arm = manifest["methods"][method]
            lrs = spec.get("lr") or [_choice(manifest, "lr", method)[0]]
            weighted = "weight_key" in arm
            cs = (spec.get("c") or [_choice(manifest, "c", method)[0]]) if weighted else [None]
            if weighted and None in cs:
                raise SystemExit(f"stage {stage!r}: no relative weight c for {method} "
                                 f"(set provisional.c.{method} or selected.c.{method})")
            for lr in lrs:
                for c in cs:
                    runs.append(make_run(manifest, method, float(lr), None if c is None else float(c), seed))
    return runs


LAMBDA_REF_BOUNDS = (1e-3, 1e5)   # outside: a calibration gone wrong, not a weight to train with


def lambda_ref(manifest: dict, method: str) -> float:
    """An arm's reference weight: methods.<arm>.lambda_ref if set, else the median
    gradient-norm ratio for <arm> in the manifest's lambda_ref_file
    (scripts/calibrate_lambda.py output, regularisers named after the train config)."""
    arm = manifest["methods"][method]
    value = arm.get("lambda_ref")
    source = f"methods.{method}.lambda_ref"
    if value is None and manifest.get("lambda_ref_file"):
        path = ROOT / manifest["lambda_ref_file"]
        source = f"{manifest['lambda_ref_file']} (regularizers.{method}.lambda_ref)"
        if path.exists():
            value = (json.loads(path.read_text())["regularizers"].get(method) or {}).get("lambda_ref")
    if value is None:
        raise SystemExit(f"no lambda_ref for {method}: {source} missing; run scripts/calibrate_lambda.py first")
    value = float(value)
    if not (LAMBDA_REF_BOUNDS[0] < value < LAMBDA_REF_BOUNDS[1]):   # also rejects nan / inf
        raise SystemExit(f"lambda_ref for {method} = {value} from {source} is implausible; check the calibration")
    return value


def make_run(manifest: dict, method: str, lr: float, c: float | None, seed: int) -> dict:
    arm = manifest["methods"][method]
    name = run_name(manifest["name"], method, lr, c, seed)
    overrides = {**manifest.get("common", {}), "optim.lr": lr, "run_name": name, "seed": seed}
    weight = None
    if c is not None:
        weight = float(f"{c * lambda_ref(manifest, method):.3g}")
        overrides[arm["weight_key"]] = weight
    args = [f"{k}={to_yaml(v)}" for k, v in overrides.items()]
    cfg = load_config(ROOT / arm["config"], args)
    return {"name": name, "method": method, "lr": lr, "c": c, "weight": weight, "seed": seed,
            "config": arm["config"], "overrides": args, "cfg": cfg}


def all_runs(manifest: dict) -> dict[str, dict]:
    """Every run of every stage that can be expanded now, by name, with its stages."""
    out = {}
    for stage in manifest["stages"]:
        try:
            runs = stage_runs(manifest, stage)
        except SystemExit:
            continue
        for run in runs:
            out.setdefault(run["name"], {**run, "stages": []})["stages"].append(stage)
    return out


def check_controlled(runs: list[dict], allowed=("optim.lr",)) -> None:
    """Raise unless runs differ only in the method keys, the seed and `allowed`."""
    def stripped(cfg):
        cfg = copy.deepcopy(cfg)
        for key in [*METHOD_KEYS, *allowed]:
            set_by_path(cfg, key, None)
        return cfg

    if not runs:
        return
    ref = stripped(runs[0]["cfg"])
    for run in runs[1:]:
        other = stripped(run["cfg"])
        if other != ref:
            diff = sorted(k for k in set(ref) | set(other) if ref.get(k) != other.get(k))
            raise SystemExit(f"{run['name']} differs from {runs[0]['name']} in {diff}, not just the method, "
                             f"learning rate or seed; fix the manifest or configs")
