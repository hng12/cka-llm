"""Summarise a sweep: what each run learned and what it retained, against plain
SFT and the base model.

    python scripts/compare_sweep.py configs/sweeps/lambda.yaml     # -> results/sweeps/<name>.md

Per method and relative weight (mean ± sd over seeds when there are several):
held-out SFT cross-entropy and representation drift (from training), the
learning tasks, and the pre-registered retention and knowledge averages (the
spec's `analysis:` block), all scored on every instance. All numbers are
Measured (our runs). Missing results show "–".
"""

import argparse
import json
import statistics

from ckallm.benchmarks.olmes import full_scores
from ckallm.paths import CHECKPOINTS, RESULTS, ROOT
from ckallm.sweeps import expand, load_spec


def training_summary(run: str) -> dict:
    """Last held-out cross-entropy and drift logged by the trainer."""
    path = CHECKPOINTS / run / "metrics.jsonl"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "val/train/ce" in row:
                out = {"val_ce": row["val/train/ce"], "drift": row.get("drift/cka_mean"), "step": row["step"]}
        out["finished"] = (CHECKPOINTS / run / "final" / "ckallm_run.json").exists()
    return out


def mean(scores: dict, tasks: list[str]):
    vals = [scores[t]["score"] for t in tasks if t in scores]
    return sum(vals) / len(vals) if vals and len(vals) == len(tasks) else None


def metrics(run: str, analysis: dict) -> dict:
    scores = full_scores(run)
    m = training_summary(run)
    m["retention"] = mean(scores, analysis["retention"])
    m["knowledge"] = mean(scores, analysis["knowledge"])
    for task in analysis["learning"]:
        m[task] = scores[task]["score"] if task in scores else None
    return m


def agg(values: list):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, 0
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else None), len(values)


def cell(values, ref=None, digits=1):
    mu, sd, n = agg(values)
    if mu is None:
        return "–"
    text = f"{mu:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")
    if ref is not None:
        text += f" ({mu - ref:+.{digits}f})"
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec")
    p.add_argument("--out", help="default: results/sweeps/<name>.md")
    args = p.parse_args()
    spec = load_spec(args.spec)
    analysis = spec["analysis"]

    record = RESULTS / "sweeps" / f"{spec['name']}.jsonl"
    seeds = set(spec["seeds"]) | ({json.loads(l)["seed"] for l in record.read_text().splitlines()}
                                  if record.exists() else set())
    groups = {}
    for run in expand(spec, sorted(seeds)):
        key = (run["method"], run["relative_weight"])
        g = groups.setdefault(key, {"weight": run["cfg"]["losses"][-1].get("weight"), "runs": [], "seeds": []})
        g["runs"].append(metrics(run["name"], analysis))
        g["seeds"].append(run["seed"])

    sft = next((g["runs"] for (method, rel), g in groups.items() if rel is None), [])
    ref = {k: agg([r.get(k) for r in sft])[0] for k in ("val_ce", "retention", "knowledge", *analysis["learning"])}
    base = full_scores("base")
    learning = analysis["learning"]

    lines = [f"# Sweep `{spec['name']}`: learning vs retention (Measured)", "",
             f"Spec: `{args.spec}`. Every number is from our runs, scored on every instance. "
             "Values are means over seeds (± sd when there are several); "
             "parentheses give the difference from plain SFT.", "",
             f"- **Retention**: mean of {len(analysis['retention'])} base-suite tasks (pre-registered; "
             "excludes GSM8K and BBH, which the SFT data teaches).",
             f"- **Knowledge**: mean of {', '.join(analysis['knowledge'])}.",
             "- **Val CE**: cross-entropy on 2k held-out SFT conversations (assistant tokens); lower = learned more.",
             "- **Drift**: mean per-layer linear CKA to the base model on held-out SFT data (1 = unchanged).",
             "- **c**: relative weight (lambda / unit weight; same strength across methods); λ: the loss weight.", "",
             "| method | c | λ | seeds | Val CE | " + " | ".join(learning) + " | Retention | Knowledge | Drift |",
             "|---|---|---|---|---|" + "---|" * len(learning) + "---|---|---|",
             f"| base model | – | – | – | – | {' | '.join('–' for _ in learning)} | "
             f"{cell([mean(base, analysis['retention'])])} | {cell([mean(base, analysis['knowledge'])])} | 1 |"]
    for (method, rel), g in sorted(groups.items(), key=lambda kv: (kv[0][1] is not None, kv[0][0], kv[0][1] or 0)):
        runs = g["runs"]
        col = lambda k, digits=1: cell([r.get(k) for r in runs], None if rel is None else ref.get(k), digits)
        lines.append(f"| {method} | {'–' if rel is None else f'{rel:g}'} | {'–' if rel is None else f'{g['weight']:g}'} | "
                     f"{','.join(map(str, g['seeds']))} | {col('val_ce', 3)} | "
                     + " | ".join(col(t) for t in learning)
                     + f" | {col('retention')} | {col('knowledge')} | {cell([r.get('drift') for r in runs], digits=3)} |")
    done = sum(r.get("finished", False) for g in groups.values() for r in g["runs"])
    total = sum(len(g["runs"]) for g in groups.values())
    lines += ["", f"{done}/{total} runs finished training."]

    out = ROOT / (args.out or f"results/sweeps/{spec['name']}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
