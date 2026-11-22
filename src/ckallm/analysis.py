"""Per-instance benchmark scores, fixed dev/test halves, bootstrap intervals and
seed statistics, for the experiment report (scripts/report.py).

Benchmarks. OLMES writes every instance's metrics (task-*-predictions.jsonl);
each instance goes to the dev or the test half by the parity of
sha256("<salt>:<task>:<doc_id>"), fixed before any result was seen. Dev
halves choose hyperparameters; test halves are only reported. A task's score
is the mean of its instances' primary metric (x 100); a suite (MMLU) is the
macro average of its subtasks, as in OLMES.

Uncertainty. bootstrap() resamples instances (within each subtask) to give an
evaluation-sampling interval for one model; paired_bootstrap() resamples the
same instances for two models (their difference). seed_stats() summarises
training variability: per-seed values, mean and sample sd (N - 1).
"""

import hashlib
import json
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np

from ckallm.benchmarks.olmes import OLMES_RESULTS, SUBSAMPLED

SALT = "ckallm-devtest-v1"
HALVES = ("dev", "test")


def half_of(task: str, doc_id, salt: str = SALT) -> str:
    h = int(hashlib.sha256(f"{salt}:{task}:{doc_id}".encode()).hexdigest(), 16)
    return HALVES[h % 2]


@lru_cache(maxsize=None)
def _read_suite(directory: Path) -> dict:
    """{task alias: {"metric", "instances": {doc_id: score}}} for one OLMES output dir."""
    out = {}
    for mfile in sorted(directory.glob("task-*-metrics.json")):
        meta = json.loads(mfile.read_text())
        cfg = meta.get("task_config", {})
        alias = cfg.get("metadata", {}).get("alias") or meta.get("task_name")
        metric = cfg.get("primary_metric")
        pfile = mfile.with_name(mfile.name.replace("-metrics.json", "-predictions.jsonl"))
        if not pfile.exists() or metric is None:
            continue
        scores = {}
        for line in pfile.read_text().splitlines():
            row = json.loads(line)
            value = row["metrics"].get(metric)
            if value is not None:
                scores[row["doc_id"]] = float(value)
        out[alias] = {"metric": metric, "instances": scores}
    return out


def instances(model: str, root: Path = OLMES_RESULTS) -> dict[str, dict]:
    """Every task of a model scored on every instance: --full runs, and runs of
    suites that are never subsampled (never the 1000-instance subsamples)."""
    out = {}
    for d in sorted((root / model).glob("*")):
        if not d.is_dir() or "_seed" in d.name:
            continue
        if d.name.endswith("_full") or d.name not in SUBSAMPLED:
            out.update(_read_suite(d))
    return out


SUITES = {"mmlu:mc::olmes": lambda alias: alias.startswith("mmlu_") and alias.endswith(":mc::olmes")
          and alias not in ("mmlu_stem:mc::olmes", "mmlu_humanities:mc::olmes",
                            "mmlu_social_sciences:mc::olmes", "mmlu_other:mc::olmes"),
          "agi_eval_english:1shot::olmes": lambda alias: alias.startswith("agi_eval_")
          and alias.endswith(":1shot::olmes") and alias != "agi_eval_english:1shot::olmes",
          "mmlu_pro:mc::none": lambda alias: alias.startswith("mmlu_pro_") and alias.endswith(":mc::none")}
# OLMES's primary score of a suite is the mean over its subtasks, except MMLU-Pro's, which
# pools the instances (checked against OLMES's own metrics.json for base-chat).
MICRO = {"mmlu_pro:mc::none"}


def task_parts(inst: dict, task: str) -> list[tuple[str, dict]]:
    """[(subtask, {doc_id: score})] making up `task` (one part unless a suite)."""
    if task in SUITES:
        return [(a, v["instances"]) for a, v in sorted(inst.items()) if SUITES[task](a)]
    return [(task, inst[task]["instances"])] if task in inst else []


def overlapping(path: Path | None = None) -> dict[str, set]:
    """{task alias: doc ids sharing any 13-token span with the SFT training data}
    (scripts/audit_overlap.py), to re-score on clean instances only."""
    path = path or Path(__file__).resolve().parents[2] / "results" / "overlap" / "tulu3_sft-ca0f30a15373.json"
    if not path.exists():
        return {}
    return {t: set(v["any"]) for t, v in json.loads(path.read_text())["tasks"].items()}


def _arrays(parts, half, exclude=None):
    exclude = exclude or {}
    return [np.array([s for d, s in scores.items() if (half is None or half_of(sub, d) == half)
                      and d not in exclude.get(sub, ())]) for sub, scores in parts]


def task_score(inst: dict, task: str, half: str | None = None, exclude: dict | None = None) -> float | None:
    """Score in points on one half (None = all instances); suites macro-average.
    exclude: {subtask: doc ids} left out (e.g. overlapping(): clean instances only)."""
    arrays = [a for a in _arrays(task_parts(inst, task), half, exclude) if len(a)]
    if not arrays:
        return None
    if task in MICRO:
        return 100 * float(np.concatenate(arrays).mean())
    return 100 * float(np.mean([a.mean() for a in arrays]))


def composite(inst: dict, tasks: list[str], half: str | None = None, exclude: dict | None = None) -> float | None:
    scores = [task_score(inst, t, half, exclude) for t in tasks]
    return None if any(s is None for s in scores) else float(np.mean(scores))


def bootstrap(inst: dict, tasks: list[str], half: str | None, other: dict | None = None,
              n: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% percentile interval of the composite over `tasks` (or of its difference
    from `other`, paired on the same instances), resampling instances."""
    rng = np.random.default_rng(seed)
    draws = np.zeros(n)
    for task in tasks:
        parts_a = task_parts(inst, task)
        parts_b = task_parts(other, task) if other is not None else None
        if not parts_a or (other is not None and not parts_b):
            return None
        parts = []
        for sub, scores in parts_a:
            docs = [d for d in scores if half is None or half_of(sub, d) == half]
            if other is not None:
                b_scores = dict(parts_b)[sub] if sub in dict(parts_b) else {}
                docs = [d for d in docs if d in b_scores]
                vals = np.array([scores[d] - b_scores[d] for d in docs])
            else:
                vals = np.array([scores[d] for d in docs])
            if not len(vals):
                return None
            parts.append(vals)
        total = sum(len(v) for v in parts)
        sub_draws = np.zeros(n)
        for vals in parts:   # resampled within each subtask, weighted as in task_score
            idx = rng.integers(0, len(vals), size=(n, len(vals)))
            sub_draws += vals[idx].mean(1) * (len(vals) / total if task in MICRO else 1 / len(parts))
        draws += 100 * sub_draws
    draws /= len(tasks)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def seed_stats(values: list[float | None]) -> dict:
    vals = [v for v in values if v is not None]
    return {"n": len(vals), "values": vals, "mean": statistics.mean(vals) if vals else None,
            "sd": statistics.stdev(vals) if len(vals) > 1 else None}


# --- trainer logs ------------------------------------------------------------------

def training_log(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def grad_rows(run_dir: Path) -> list[dict]:
    """Per-loss gradient-norm diagnostics. Jobs started before 2026-11-17 01:00 logged
    grad/cos_* even when the anchor gradient was ~0, where the norm-based estimate is noise:
    those values (|cos| > 1, or weighted anchor gradient < 1e-3 of CE's) are dropped."""
    out = []
    for row in training_log(run_dir):
        if not any(k.startswith("grad/") for k in row):
            continue
        row = dict(row)
        for k in [k for k in row if k.startswith("grad/cos_ce_")]:
            name = k[len("grad/cos_ce_"):]
            weighted = row.get(f"grad_weighted/{name}") or 0.0
            if abs(row[k]) > 1 or weighted < 1e-3 * (row.get("grad/ce") or 0.0):
                row[k] = None
        out.append(row)
    return out


def eval_rows(run_dir: Path) -> list[dict]:
    """Trainer evaluations (held-out SFT CE, C4 CE, drift), one per evaluated step."""
    rows = {}
    for row in training_log(run_dir):
        if any(k.startswith(("val/", "dev/", "drift/")) for k in row):
            rows[row["step"]] = {**rows.get(row["step"], {}), **row}
    return [rows[s] for s in sorted(rows)]


def at_step(run_dir: Path, step: int) -> dict:
    """The trainer evaluation at (or, failing that, last before) `step`."""
    best = {}
    for row in eval_rows(run_dir):
        if row["step"] <= step:
            best = row
    return best
