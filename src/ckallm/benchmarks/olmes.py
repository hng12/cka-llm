"""OLMES runs: build launch commands for registry models and read their scores.

Standard library + yaml only, so it works inside the OLMES env (envs/olmes),
where the rest of ckallm (torch 2.11, transformers 5) is not installed.
"""

import json
from pathlib import Path

import yaml

from ckallm.paths import CHECKPOINTS, CONFIGS, RESULTS, ROOT

REGISTRY = CONFIGS / "models" / "registry.yaml"
OLMES_CONFIG = CONFIGS / "benchmarks" / "olmes.yaml"
REPORTED = CONFIGS / "benchmarks" / "olmo2_1b_reported.yaml"
OLMES_RESULTS = RESULTS / "olmes"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def suite_dir(model: str, suite: str, seed: int | None = None, full: bool = False,
              root: Path = OLMES_RESULTS) -> Path:
    """results/olmes/<model>/<suite>[_seed<N>][_full]; only the bare name is the paper protocol."""
    slug = suite.replace("::", "__").replace(":", "_")
    slug += "" if seed is None else f"_seed{seed}"
    return root / model / (slug + ("_full" if full else ""))


def checkpoint_dir(model: str) -> Path:
    """checkpoints/<run>/final for a run name; checkpoints/<run>/snapshots/step_<N>
    for "<run>@<N>" (an intermediate snapshot, at optimizer step N)."""
    run, _, step = model.partition("@")
    return CHECKPOINTS / run / (f"snapshots/step_{int(step):07d}" if step else "final")


def model_entry(model: str) -> dict:
    """The registry entry for `model`, or, for a training run name ("<run>" or
    "<run>@<step>"), an entry pointing at its exported model."""
    registry = load_yaml(REGISTRY)
    if model in registry:
        return registry[model]
    path = checkpoint_dir(model)
    if (path / "config.json").exists():
        return {"path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), "role": "ours"}
    raise KeyError(f"{model!r} is neither in {REGISTRY} nor an exported run under {CHECKPOINTS}")


def launch_args(model: str, suite: str, out_dir: Path, *, limit: int | None = None,
                seed: int | None = None, batch_size: str | None = None, gpus: int = 0) -> list[str]:
    """`python -m oe_eval.launch` arguments for one model (see model_entry) and suite."""
    entry = model_entry(model)
    cfg = load_yaml(OLMES_CONFIG)
    model_args = dict(cfg["model_args"])
    if "peft" in entry:
        model_args["peft"] = str(CONFIGS.parent / entry["peft"])
    if "path" in entry:
        args = ["--model", str(CONFIGS.parent / entry["path"])]
    else:
        args = ["--model", entry["repo"], "--revision", entry["revision"]]
    args += ["--model-args", json.dumps(model_args), "--task", suite, "--output-dir", str(out_dir),
             "--batch-size", str(batch_size or cfg["batch_size"]), "--gpus", str(gpus)]
    if limit is not None:
        args += ["--limit", str(limit)]
    if seed is not None:
        args += ["--random-subsample-seed", str(seed)]
    return args


def read_scores(out_dir: Path) -> dict[str, dict]:
    """alias -> {"score": primary score in %, "metrics": every numeric metric in %,
    "n": instances, "format": mc/rc if chosen}."""
    metrics = json.loads((out_dir / "metrics.json").read_text())
    scores = {}
    for t in metrics["tasks"]:
        meta = t.get("task_config", {}).get("metadata", {})
        scores[t["alias"]] = {
            "score": 100 * t["metrics"]["primary_score"],
            "metrics": {k: 100 * v for k, v in t["metrics"].items() if isinstance(v, (int, float))},
            "n": t.get("num_instances"),
            "format": meta.get("used_mc_or_rc"),
        }
    return scores


def column_score(scores: dict, spec) -> float | None:
    """Score for a reported-table column: an OLMES alias (its primary score), or
    {task: alias, metric: name} when the paper reports a non-primary metric."""
    if isinstance(spec, str):
        return scores.get(spec, {}).get("score")
    return scores.get(spec["task"], {}).get("metrics", {}).get(spec["metric"])


# Suites whose paper protocol scores a 1000-instance subsample (docs/OLMO2_REPRODUCTION.md
# section 4.1); every other suite already uses all instances.
SUBSAMPLED = ("core_9mcqa__olmes", "olmo_2_generative__olmes")


def full_scores(model: str, root: Path = OLMES_RESULTS) -> dict[str, dict]:
    """All scores for a model on every instance: --full runs, plus paper-protocol
    runs of suites that are not subsampled. Subsampled suites without a --full
    run are left out rather than mixed in."""
    scores = {}
    for d in sorted((root / model).glob("*")):
        if not (d / "metrics.json").exists() or "_seed" in d.name:
            continue
        if d.name.endswith("_full") or d.name not in SUBSAMPLED:
            scores.update(read_scores(d))
    return scores


def model_scores(model: str, root: Path = OLMES_RESULTS) -> dict[str, dict]:
    """All scores for a model from its paper-protocol runs (no _seed/_full variants)."""
    scores = {}
    for d in sorted((root / model).glob("*")):
        if (d / "metrics.json").exists() and "_seed" not in d.name and not d.name.endswith("_full"):
            scores.update(read_scores(d))
    return scores
