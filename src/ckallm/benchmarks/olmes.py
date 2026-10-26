"""OLMES runs: build launch commands for registry models and read their scores.

Standard library + yaml only, so it works inside the OLMES env (envs/olmes),
where the rest of ckallm (torch 2.11, transformers 5) is not installed.
"""

import json
from pathlib import Path

import yaml

from ckallm.paths import CONFIGS, RESULTS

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


def launch_args(model: str, suite: str, out_dir: Path, *, limit: int | None = None,
                seed: int | None = None, batch_size: str | None = None, gpus: int = 0) -> list[str]:
    """`python -m oe_eval.launch` arguments for one registry model and suite."""
    entry = load_yaml(REGISTRY)[model]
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


def model_scores(model: str, root: Path = OLMES_RESULTS) -> dict[str, dict]:
    """All scores for a model from its paper-protocol runs (no _seed/_full variants)."""
    scores = {}
    for d in sorted((root / model).glob("*")):
        if (d / "metrics.json").exists() and "_seed" not in d.name and not d.name.endswith("_full"):
            scores.update(read_scores(d))
    return scores
