"""Tabulate OLMES results: reproduction of the OLMo 2 paper and retention across models.

    python scripts/compare_olmes.py            # writes results/olmes/summary.md
    python scripts/compare_olmes.py --root /tmp/check

Runs in either env (standard library + yaml).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ckallm.benchmarks.olmes import (OLMES_RESULTS, REGISTRY, REPORTED,  # noqa: E402
                                     load_yaml, model_scores, read_scores)

# Suites OLMES reports beyond the paper's 10 columns (retention extras).
EXTRA = {
    "core_9mcqa": "core_9mcqa::olmes", "ARC_E": "arc_easy::olmes", "BoolQ": "boolq::olmes",
    "CSQA": "csqa::olmes", "OBQA": "openbookqa::olmes", "PIQA": "piqa::olmes",
    "SIQA": "socialiqa::olmes", "CoQA": "coqa::olmes", "SQuAD": "squad::olmes",
    "Jeopardy": "jeopardy::olmes", "BBH": "bbh:cot-v1::olmes",
}


def fmt(x, signed=False):
    if x is None:
        return "–"
    return f"{x:+.1f}" if signed else f"{x:.1f}"


def paper_row(scores: dict, columns: dict) -> dict:
    row = {c: scores.get(alias, {}).get("score") for c, alias in columns.items()}
    vals = [v for v in row.values() if v is not None]
    row["Avg"] = sum(vals) / len(vals) if len(vals) == len(columns) else None
    return row


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def variant_scores(model_dir: Path, suffix: str) -> dict:
    scores = {}
    for d in model_dir.glob(f"*{suffix}"):
        if (d / "metrics.json").exists():
            scores.update(read_scores(d))
    return scores


def instruct_section(models: list, registry: dict, scores: dict, rep: dict, tol: float) -> list[str]:
    """Post-trained suite vs the paper / model cards, averaged over the columns we can run."""
    ins = rep["instruct"]
    out = ["## Reproduction of the post-trained (instruct-suite) numbers", "",
           f"Reported: {ins['source']} (Instruct row = paper Table 23). AE2 and Safety need "
           "external judges and are not run, so averages use only the benchmarks measured.", ""]
    for m in models:
        key = registry[m].get("reported_instruct")
        if not key:
            continue
        paper, rows, shared = ins["reported"][key], [], []
        for c, alias in ins["columns"].items():
            ours = scores[m].get(alias, {}).get("score")
            d = None if ours is None else ours - paper[c]
            if ours is not None:
                shared.append((paper[c], ours))
            rows.append([c, fmt(paper[c]), fmt(ours), fmt(d, signed=True),
                         "" if d is None else ("✓" if abs(d) <= tol else "✗")])
        if shared:
            pa, oa = (sum(x) / len(shared) for x in zip(*shared))
            rows.append([f"Avg over the {len(shared)} measured", fmt(pa), fmt(oa), fmt(oa - pa, signed=True),
                         "✓" if abs(oa - pa) <= tol else "✗"])
        out += [f"### {m} vs reported `{key}`", "", table(["benchmark", "reported", "ours", "Δ", ""], rows), ""]
    return out


def seed_study(model_dir: Path) -> list[str]:
    """Paper subsample (seed 1234) vs seeds 1, 2 and every instance, for tasks OLMES subsamples."""
    seeds = {s: variant_scores(model_dir, f"_seed{s}") for s in (1, 2)}
    full = variant_scores(model_dir, "_full")
    if not (seeds[1] or full):
        return []
    paper = model_scores(model_dir.name, model_dir.parent)
    tasks = [a for a in seeds[1] if a.endswith("::olmes") and ":mc::" not in a and ":rc::" not in a]
    rows = []
    for a in sorted(tasks, key=lambda a: (a != "core_9mcqa::olmes", a)):
        vals = [paper.get(a, {}).get("score")] + [seeds[s].get(a, {}).get("score") for s in (1, 2)]
        mean = sum(vals) / 3 if None not in vals else None
        n = paper.get(a, {}).get("n"), full.get(a, {}).get("n")
        rows.append([a, fmt(vals[0]), fmt(vals[1]), fmt(vals[2]), fmt(mean),
                     fmt(full.get(a, {}).get("score")), f"{n[0]} / {n[1]}"])
    return [f"## Subsample seeds ({model_dir.name})", "",
            "OLMES evaluates large tasks on 1000 sampled instances (seed 1234 in the paper). "
            "Tasks it doesn't subsample are identical across seeds (determinism check).", "",
            table(["task", "seed 1234 (paper)", "seed 1", "seed 2", "mean", "all instances",
                   "instances (paper / all)"], rows), ""]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OLMES_RESULTS)
    root = p.parse_args().root
    rep = load_yaml(REPORTED)
    registry = load_yaml(REGISTRY)
    columns, tol = rep["columns"], rep["tolerance"]
    cols = list(columns) + ["Avg"]
    models = [m for m in registry if (root / m).exists()]
    scores = {m: model_scores(m, root) for m in models}
    out = ["# OLMES results", "",
           f"Protocol: OLMo 2 paper base-model evaluation (OLMES). Reported numbers: {rep['source']}.", ""]

    out += ["## Reproduction of the paper", "",
            f"Δ = ours − reported; ✓ if |Δ| ≤ {tol} point.", ""]
    for m in models:
        key = registry[m].get("reported")
        if not key:
            continue
        ours, paper = paper_row(scores[m], columns), rep["reported"][key]
        rows = []
        for c in cols:
            d = None if ours[c] is None else ours[c] - paper[c]
            ok = "" if d is None else ("✓" if abs(d) <= tol else "✗")
            rows.append([c, fmt(paper[c]), fmt(ours[c]), fmt(d, signed=True), ok])
        out += [f"### {m} vs reported `{key}` ({registry[m].get('note', '')})", "",
                table(["benchmark", "reported", "ours", "Δ", ""], rows), ""]

    if "instruct" in rep:
        out += instruct_section(models, registry, scores, rep, tol)

    out += ["## Multiple-choice vs cloze formulation", "",
            "OLMES scores ARC/HellaSwag/WinoGrande both ways and reports the better one.", ""]
    rows = []
    for m in models:
        for task in ("arc_challenge", "hellaswag", "winogrande"):
            s = scores[m]
            best = s.get(f"{task}::olmes", {})
            rows.append([m, task, fmt(s.get(f"{task}:mc::olmes", {}).get("score")),
                         fmt(s.get(f"{task}:rc::olmes", {}).get("score")), fmt(best.get("score")),
                         best.get("format") or "–"])
    out += [table(["model", "task", "MC", "cloze", "reported (best)", "chosen"], rows), ""]

    out += ["## All models (paper benchmarks)", ""]
    base = paper_row(scores["base"], columns) if "base" in scores else None
    rows = []
    for m in models:
        row = paper_row(scores[m], columns)
        rows.append([m] + [fmt(row[c]) for c in cols])
        if base and m != "base" and row["Avg"] is not None and base["Avg"]:
            rows.append([f"&nbsp;&nbsp;Δ vs base"] + [fmt(None if row[c] is None or base[c] is None
                                                         else row[c] - base[c], signed=True) for c in cols])
    out += [table(["model"] + cols, rows), ""]

    out += seed_study(root / "base")

    out += ["## All models (other OLMES tasks)", ""]
    rows = [[m] + [fmt(scores[m].get(a, {}).get("score")) for a in EXTRA.values()] for m in models]
    out += [table(["model"] + list(EXTRA), rows), ""]

    text = "\n".join(out)
    (root / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
