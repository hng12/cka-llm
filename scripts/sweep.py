"""Expand a sweep spec into training runs, check that they are controlled, and
submit them with their evaluations chained.

    python scripts/sweep.py configs/sweeps/lambda.yaml              # list the runs (dry run)
    python scripts/sweep.py configs/sweeps/lambda.yaml --submit     # sbatch training + evaluation
    python scripts/sweep.py configs/sweeps/lambda.yaml --submit --after 123   # once job 123 (data) succeeds
    python scripts/sweep.py configs/sweeps/lambda.yaml --seeds 1 2 --only sft mse:0.3 cka:1 --submit

A spec (configs/sweeps/*.yaml; see ckallm/sweeps.py) lists methods, a grid of
relative weights and seeds; `eval:` holds the run_olmes.py argument sets each
finished run is evaluated with.

Before listing or submitting, all runs are checked to differ only in the method
(losses, teacher, weighting, adapter) and the seed: same data and data order per
seed, steps, batch, optimiser, schedule, precision and sequence length.
Already finished or queued runs are not resubmitted.
"""

import argparse
import datetime
import getpass
import json
import subprocess

from ckallm.paths import CHECKPOINTS, RESULTS, ROOT
from ckallm.sweeps import check_controlled, expand, load_spec
from ckallm.training import describe_run


def queued_jobs() -> set[str]:
    out = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-o", "%j"], capture_output=True, text=True)
    return set(out.stdout.split()) if out.returncode == 0 else set()


def sbatch(args: list[str]) -> str:
    out = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"sbatch {' '.join(args[:3])} ... failed: {out.stderr.strip()}")
    return out.stdout.strip().split(";")[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", help="sweep spec (configs/sweeps/*.yaml)")
    p.add_argument("--seeds", type=int, nargs="+", help="override the spec's seeds")
    p.add_argument("--only", nargs="+", metavar="METHOD[:REL]", help="subset, e.g. sft cka:0.3")
    p.add_argument("--submit", action="store_true", help="submit (default: list the runs)")
    p.add_argument("--no-eval", action="store_true", help="training jobs only")
    p.add_argument("--after", metavar="JOBID", help="start training only after this job succeeds (e.g. data prep)")
    args = p.parse_args()

    spec = load_spec(args.spec)
    runs = expand(spec, args.seeds, args.only)
    if not runs:
        raise SystemExit("no runs selected")
    check_controlled(expand(spec, args.seeds), spec.get("allow_differences", ()))   # the whole sweep
    print(f"{len(runs)} runs, controlled (differ only in method and seed)")
    for run in runs:
        print(f"  {run['name']:28s} {describe_run(run['cfg'])}")
    if not args.submit:
        print("dry run; add --submit to queue them")
        return

    queued = queued_jobs()
    record = RESULTS / "sweeps" / f"{spec['name']}.jsonl"
    record.parent.mkdir(parents=True, exist_ok=True)
    for run in runs:
        name = run["name"]
        if f"train-{name}" in queued:
            print(f"skip {name}: already queued")
            continue
        finished = (CHECKPOINTS / name / "final" / "ckallm_run.json").exists()
        after = [f"--dependency=afterok:{args.after}", "--kill-on-invalid-dep=yes"] if args.after else []
        train_id = None if finished else sbatch([*after, f"--job-name=train-{name}", "slurm/train.sbatch",
                                                 run["config"], "--set", *run["overrides"]])
        eval_ids = []
        for eval_args in ([] if args.no_eval else spec.get("eval", [])):
            dep = [f"--dependency=afterok:{train_id}", "--kill-on-invalid-dep=yes"] if train_id else []
            eval_ids.append(sbatch([*dep, f"--job-name=olmes-{name}", "slurm/run_olmes.sbatch",
                                    name, *eval_args.split()]))
        print(f"{name}: train {train_id or 'finished'}, eval {' '.join(eval_ids) or '-'}")
        with open(record, "a") as f:
            f.write(json.dumps({"run": name, "method": run["method"], "relative_weight": run["relative_weight"],
                                "seed": run["seed"], "config": run["config"], "overrides": run["overrides"],
                                "describe": describe_run(run["cfg"]), "train_job": train_id, "eval_jobs": eval_ids,
                                "submitted": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
    print(f"recorded in {record.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
