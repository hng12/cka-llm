"""Run a staged experiment (configs/experiments/*.yaml; see ckallm/experiments.py).

    python scripts/experiment.py configs/experiments/cka_main.yaml list               # every run + status
    python scripts/experiment.py configs/experiments/cka_main.yaml compute            # GPU-hour estimate
    python scripts/experiment.py configs/experiments/cka_main.yaml submit noise_floor # sbatch a stage
    python scripts/experiment.py configs/experiments/cka_main.yaml submit lambda --only cka --dry-run
    python scripts/experiment.py configs/experiments/cka_main.yaml evaluate           # submit missing evals
    python scripts/experiment.py configs/experiments/cka_main.yaml prune              # drop evaluated snapshots
    python scripts/experiment.py configs/experiments/cka_main.yaml resume             # relaunch died runs
    python scripts/experiment.py configs/experiments/cka_main.yaml submit replay_screen --pause-at 3358
    python scripts/experiment.py configs/experiments/cka_main.yaml pause <run> --at 3358
    python scripts/experiment.py configs/experiments/cka_main.yaml continue <run> [--pause-at 6717]

Before anything is submitted, every run the manifest can expand (all stages)
is checked to differ only in the arm, its regulariser weight, the learning
rate and the seed. Finished, running and queued runs are never resubmitted;
training jobs past the time limit (13 h) checkpoint and resubmit themselves. `resume`
resubmits launched runs whose job died (they continue from their latest checkpoint),
at most MAX_RESUME_ATTEMPTS times from the same checkpoint.
Snapshots and final models submit their own evaluations (auto_eval);
`evaluate` catches any that are missing (failed submission, failed job).
A paused run (--pause-at / `pause`: it checkpoints at that step and stops) is an
exact prefix of the full run: `continue` resumes it, `resume` and `pending` skip it.
"""

import argparse
import datetime
import getpass
import json
import os
import shutil
import subprocess

from ckallm.benchmarks.olmes import checkpoint_dir, load_yaml, suite_dir, OLMES_CONFIG
from ckallm.experiments import all_runs, check_controlled, load_manifest, stage_runs
from ckallm.paths import CHECKPOINTS, RESULTS, ROOT
from ckallm.training import describe_run
from ckallm.training.trainer import PAUSE_FILE

# Seconds per optimizer step on one H200 (batch 128, max length 4096, eval included),
# measured on the 2026-11-15 pilot (100k subset; checkpoints/lam-*/metrics.jsonl).
S_PER_STEP = {"sft": 5.9, "mse": 7.3, "cka_mid": 7.35, "cka": 8.0, "cka_ema": 8.4,
              "cka_pt": 8.5, "replay": 7.9, "kl_pt": 8.6, "sft_new": 5.9, "sft_rep": 5.9,
              "cka_dynamic": 8.0}   # cka_dynamic: the same computation as cka, another weight
# cka_pt, replay, kl_pt: 30-step smoke runs (7.6, 7.0 and 7.7 s/step; 2026-12-04 and 12-06) + evaluation
EVAL_H100_HOURS = {"retention": 0.9, "learning": 0.5}   # per exported model, every instance
MAX_EVAL_ATTEMPTS = 3   # automatic evaluation attempts per (model, arguments), the auto-eval included
MAX_RESUME_ATTEMPTS = 2  # automatic relaunches of a died run from the same checkpoint
MIN_FREE_GB = 100       # a run needs ~36 GB while it saves a checkpoint (old + new state); 2026-11-24
                        # every running job died of "disk quota exceeded"
MIN_FREE_FILES = 1_000  # the shared project space also has a file-count quota (5M), full on 2026-12-02;
                        # a run writes ~10 files per snapshot, its evaluation ~300


def queued() -> set[str]:
    out = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-o", "%j"], capture_output=True, text=True)
    if out.returncode != 0:   # never read a failed squeue as "nothing queued": that would resubmit live runs
        raise SystemExit(f"squeue failed: {out.stderr.strip()}")
    return set(out.stdout.split())


def sbatch(args: list[str]) -> str:
    out = subprocess.run(["sbatch", "--parsable", *args], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"sbatch {' '.join(args[:3])} ... failed: {out.stderr.strip()}")
    return out.stdout.strip().split(";")[0]


def progress(name: str) -> tuple[int, int | None]:
    """(last logged step, total steps) of a run, from its own logs."""
    run = CHECKPOINTS / name
    step, total = 0, None
    if (run / "run_info.jsonl").exists():
        total = json.loads((run / "run_info.jsonl").read_text().splitlines()[-1]).get("total_steps")
    if (run / "metrics.jsonl").exists():
        lines = (run / "metrics.jsonl").read_text().splitlines()
        step = json.loads(lines[-1])["step"] if lines else 0
    return step, total


def pack_dir(manifest: dict):
    return RESULTS / "experiments" / manifest["name"] / "packs"


def packs_of(manifest: dict) -> dict[str, list[str]]:
    """run name -> names of the packs (multi-run GPU jobs) it belongs to."""
    out = {}
    for path in sorted(pack_dir(manifest).glob("*.json")):
        if path.name.endswith(".state.json"):
            continue
        for run in json.loads(path.read_text())["runs"]:
            out.setdefault(run["name"], []).append(path.stem)
    return out


def status(name: str, jobs: set[str], packs: dict | None = None) -> str:
    if (CHECKPOINTS / name / "final" / "ckallm_run.json").exists():
        return "finished"
    step, total = progress(name)
    active = f"train-{name}" in jobs or any(f"pack-{p}" in jobs for p in (packs or {}).get(name, []))
    pause = pause_step(name)
    if not active and pause is not None and checkpoint_step(name) >= pause:
        return f"paused {checkpoint_step(name)}/{total}"
    state = "queued/running" if active else ("stopped" if step else "not started")
    return f"{state} {step}/{total}" if step else state


def checkpoint_step(name: str) -> int:
    """Step of a run's latest complete resumable checkpoint (0: none)."""
    ckpts = sorted(p.name for p in (CHECKPOINTS / name / "checkpoints").glob("step_*") if not p.name.endswith(".partial"))
    return int(ckpts[-1].split("_")[1]) if ckpts else 0


def pause_step(name: str) -> int | None:
    path = CHECKPOINTS / name / PAUSE_FILE
    return int(path.read_text()) if path.exists() else None


def set_pause(name: str, step: int | None):
    path = CHECKPOINTS / name / PAUSE_FILE
    if step is None:
        path.unlink(missing_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{step}\n")


def exports(name: str) -> list[str]:
    """Model names of a run's exports: <run>@<step> snapshots, then <run> (final)."""
    snaps = sorted((CHECKPOINTS / name / "snapshots").glob("step_*"))
    out = [f"{name}@{int(p.name.split('_')[1])}" for p in snaps if (p / "config.json").exists()]
    if (CHECKPOINTS / name / "final" / "config.json").exists():
        out.append(name)
    return out


def step_of(model: str) -> int | None:
    """The snapshot step in an export's name (<run>@<step>); None for a final model."""
    return int(model.split("@")[1]) if "@" in model else None


def eval_jobs(manifest: dict, final: bool, step: int | None = None) -> list[list[str]]:
    """The run_olmes.py argument sets an export gets: the runs' own auto_eval jobs (`jobs`, plus
    `jobs_from_step: {STEP: [...]}` for snapshots from STEP on and for final models), plus the
    manifest's final_eval jobs for final models (submitted by `evaluate`)."""
    spec = manifest.get("common", {}).get("auto_eval") or {}
    jobs = list(spec.get("jobs", []))
    for start, extra in (spec.get("jobs_from_step") or {}).items():
        if final or (step is not None and step >= int(start)):
            jobs += list(extra)
    if final:
        jobs += list(spec.get("final_jobs", [])) + list(manifest.get("final_eval", []))
    return [j.split() if isinstance(j, str) else list(j) for j in jobs]


def suites_of(args: list[str]) -> tuple[list[str], bool]:
    groups = load_yaml(OLMES_CONFIG)["groups"]
    suites = [s for i, a in enumerate(args) if a == "--group" for s in groups[args[i + 1]]]
    if "--suites" in args:
        i = args.index("--suites") + 1
        while i < len(args) and not args[i].startswith("--"):
            suites.append(args[i])
            i += 1
    return suites, "--full" in args


def eval_done(model: str, args: list[str]) -> bool:
    suites, full = suites_of(args)
    return all((suite_dir(model, s, full=full) / "metrics.json").exists() for s in suites)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("stage", nargs="?")
    cp = sub.add_parser("compute")
    cp.add_argument("stage", nargs="?")
    sb = sub.add_parser("submit")
    sb.add_argument("stages", nargs="+")
    sb.add_argument("--only", nargs="+", metavar="METHOD")
    sb.add_argument("--runs-per-gpu", type=int, help="default: the manifest's packing.runs_per_gpu (else 1)")
    sb.add_argument("--seeds", type=int, nargs="+")
    sb.add_argument("--dry-run", action="store_true")
    sb.add_argument("--pause-at", type=int, metavar="STEP", help="each run checkpoints at STEP and stops "
                    "(`continue` resumes it): screen settings on a prefix of the real run")
    pa = sub.add_parser("pause", help="make runs checkpoint at a step and stop (read by the trainer every step)")
    pa.add_argument("runs", nargs="+")
    pa.add_argument("--at", type=int, required=True, metavar="STEP")
    co = sub.add_parser("continue", help="resume paused runs (optionally until a later pause step)")
    co.add_argument("runs", nargs="+")
    co.add_argument("--pause-at", type=int, metavar="STEP")
    co.add_argument("--dry-run", action="store_true")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--dry-run", action="store_true")
    sub.add_parser("pending", help="exit 0 if any run is unfinished or any evaluation is queued or missing")
    pr = sub.add_parser("prune")
    pr.add_argument("--dry-run", action="store_true")
    rs = sub.add_parser("resume", help="resubmit launched runs that stopped unfinished (their job died)")
    rs.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    manifest = load_manifest(args.manifest)
    runs = all_runs(manifest)
    allowed = ("optim.lr", *manifest.get("also_varies", []))   # keys the manifest lets its arms differ in
    check_controlled(list(runs.values()), allowed)
    jobs = queued()
    packs = packs_of(manifest)
    record = RESULTS / "experiments" / manifest["name"] / "submissions.jsonl"

    if args.cmd in ("list", "compute"):
        selected = [r for r in runs.values() if not args.stage or args.stage in r["stages"]]
        steps = manifest["planned_steps"]
        total_new = 0.0
        for r in selected:
            hours = S_PER_STEP[r["method"]] * steps / 3600
            st = status(r["name"], jobs, packs)
            new = 0.0 if st == "finished" else hours * (1 - progress(r["name"])[0] / steps)
            total_new += new
            if args.cmd == "list":
                print(f"{r['name']:34s} {','.join(r['stages']):24s} {st:22s} {describe_run(r['cfg'])}")
            else:
                print(f"{r['name']:34s} {','.join(r['stages']):24s} {hours:5.1f} H200-h  remaining {new:5.1f}")
        n_exports = len(selected) * 4
        print(f"\n{len(selected)} runs; remaining training ~{total_new:.0f} H200-hours; evaluation of "
              f"{n_exports} exports ~{n_exports * sum(EVAL_H100_HOURS.values()):.0f} H100-hours")
        return

    if args.cmd == "submit":
        todo, seen = [], set()
        for stage in args.stages:
            for run in stage_runs(manifest, stage, args.seeds, args.only):
                if run["name"] not in seen:
                    seen.add(run["name"])
                    todo.append({**run, "stage": stage})
        check_controlled(list(runs.values()) + todo, allowed)
        ready = []
        for run in todo:
            st = status(run["name"], jobs, packs)
            if st == "finished" or st.startswith(("queued", "paused")):
                print(f"skip {run['name']}: {st}")
            else:
                ready.append(run)
        packing = manifest.get("packing") or {}
        k = args.runs_per_gpu or packing.get("runs_per_gpu", 1)
        packable = set(packing.get("methods") or {r["method"] for r in ready})
        # Longest expected runs together, so a pack's runs finish at about the same time; arms
        # that gain nothing from sharing a GPU (packing.methods) get one each.
        ready.sort(key=lambda r: (-S_PER_STEP[r["method"]], r["method"], r["seed"], r["lr"]))
        shared = [r for r in ready if r["method"] in packable]
        groups = [shared[i:i + k] for i in range(0, len(shared), k)] + \
                 [[r] for r in ready if r["method"] not in packable]
        record.parent.mkdir(parents=True, exist_ok=True)
        pack_dir(manifest).mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%m%d%H%M")
        for i, group in enumerate(groups):
            names = [r["name"] for r in group]
            if args.dry_run:
                print(f"would submit {'one GPU' if len(group) == 1 else f'one GPU for {len(group)} runs'}: "
                      + "; ".join(f"{r['name']} ({describe_run(r['cfg'])})" for r in group))
                continue
            for r in group:
                set_pause(r["name"], args.pause_at)
            if len(group) == 1:
                run = group[0]
                job = sbatch([f"--job-name=train-{run['name']}", "slurm/train.sbatch", run["config"], "--set",
                              *run["overrides"]])
                pack = None
            else:
                pack = f"{'+'.join(sorted({r['stage'] for r in group}))}-{stamp}-{i}"
                path = pack_dir(manifest) / f"{pack}.json"
                path.write_text(json.dumps({"runs": [{"name": r["name"], "args": [r["config"], "--set", *r["overrides"]]}
                                                     for r in group]}, indent=1) + "\n")
                job = sbatch([f"--job-name=pack-{pack}", "slurm/train_pack.sbatch", str(path.relative_to(ROOT))])
            print(f"{', '.join(names)}: job {job}" + (f" (pack {pack})" if pack else ""))
            with open(record, "a") as f:
                for run in group:
                    f.write(json.dumps({"run": run["name"], "stage": run["stage"], "method": run["method"],
                                        "lr": run["lr"], "c": run["c"], "weight": run["weight"], "seed": run["seed"],
                                        "config": run["config"], "overrides": run["overrides"],
                                        "describe": describe_run(run["cfg"]), "job": job, "pack": pack,
                                        "pause_at": args.pause_at,
                                        "submitted": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
        return

    if args.cmd == "evaluate":   # at most MAX_EVAL_ATTEMPTS per (model, arguments): no endless retries
        attempts_file = RESULTS / "experiments" / manifest["name"] / "eval_attempts.json"
        attempts = json.loads(attempts_file.read_text()) if attempts_file.exists() else {}
        for name in runs:
            for model in exports(name):
                for job_args in eval_jobs(manifest, final="@" not in model, step=step_of(model)):
                    key = f"{model} {' '.join(job_args)}"
                    if eval_done(model, job_args) or f"olmes-{model}" in jobs:
                        continue
                    # the export's own auto-eval job counts as the first attempt
                    if attempts.get(key, 1) >= MAX_EVAL_ATTEMPTS:
                        print(f"giving up on {key}: {MAX_EVAL_ATTEMPTS} attempts without results (see logs/olmes-{model}-*.out)")
                        continue
                    if args.dry_run:
                        print(f"would evaluate {key}")
                        continue
                    job = sbatch([f"--job-name=olmes-{model}", "slurm/run_olmes.sbatch", model, *job_args])
                    attempts[key] = attempts.get(key, 1) + 1
                    print(f"{key} -> {job}")
        attempts_file.parent.mkdir(parents=True, exist_ok=True)
        attempts_file.write_text(json.dumps(attempts, indent=1) + "\n")
        return

    if args.cmd == "pending":
        attempts_file = RESULTS / "experiments" / manifest["name"] / "eval_attempts.json"
        attempts = json.loads(attempts_file.read_text()) if attempts_file.exists() else {}
        busy = [n for n in runs if status(n, jobs, packs) != "finished" and not status(n, jobs, packs).startswith("paused")]
        for name in runs:
            for model in exports(name):
                for job_args in eval_jobs(manifest, final="@" not in model, step=step_of(model)):
                    key = f"{model} {' '.join(job_args)}"
                    if not eval_done(model, job_args) and (f"olmes-{model}" in jobs or attempts.get(key, 1) < MAX_EVAL_ATTEMPTS):
                        busy.append(key)
        print(f"{len(busy)} pending" + (f": {', '.join(busy[:5])}" + (" ..." if len(busy) > 5 else "") if busy else ""))
        raise SystemExit(0 if busy else 1)

    if args.cmd == "pause":
        for name in args.runs:
            if name not in runs:
                raise SystemExit(f"unknown run {name}")
            set_pause(name, args.at)
            print(f"{name}: pauses at step {args.at} ({status(name, jobs, packs)}; a running job reads it every step)")
        return

    if args.cmd == "continue":   # paused runs, from their checkpoint, with the commands they were launched with
        for name in args.runs:
            st = status(name, jobs, packs) if name in runs else "unknown"
            if not st.startswith("paused"):
                raise SystemExit(f"{name} is not paused ({st})")
        for name in args.runs:
            run, stage = runs[name], next(s for s in runs[name]["stages"])
            if args.dry_run:
                print(f"would continue {name} ({status(name, jobs, packs)})" +
                      (f" until step {args.pause_at}" if args.pause_at else ""))
                continue
            set_pause(name, args.pause_at)
            job = sbatch([f"--job-name=train-{name}", "slurm/train.sbatch", run["config"], "--set", *run["overrides"]])
            print(f"continued {name} from step {checkpoint_step(name)}: job {job}")
            with open(record, "a") as f:
                f.write(json.dumps({"run": name, "stage": stage, "method": run["method"], "lr": run["lr"], "c": run["c"],
                                    "weight": run["weight"], "seed": run["seed"], "config": run["config"],
                                    "overrides": run["overrides"], "describe": describe_run(run["cfg"]), "job": job,
                                    "pack": None, "continued_from": f"{name}@{checkpoint_step(name)}",
                                    "pause_at": args.pause_at,
                                    "submitted": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
        if not args.dry_run and "keeper-main" not in jobs:   # the keeper stops once only paused runs are left
            print(f"keeper: job {sbatch(['slurm/keeper.sbatch'])}")
        return

    if args.cmd == "resume":   # runs launched before (submissions record) whose job died unfinished
        if (ROOT / "HOLD").exists():
            print("HOLD exists: not resuming")
            return
        attempts_file = RESULTS / "experiments" / manifest["name"] / "resume_attempts.json"
        attempts = json.loads(attempts_file.read_text()) if attempts_file.exists() else {}
        launched = {}
        for line in (record.read_text().splitlines() if record.exists() else []):
            entry = json.loads(line)
            launched.setdefault(entry["run"], entry["stage"])
        free_gb = shutil.disk_usage(CHECKPOINTS).free / 2**30
        free_files = os.statvfs(CHECKPOINTS).f_favail
        for name, stage in launched.items():
            st = status(name, jobs, packs) if name in runs else "finished"
            if st == "finished" or st.startswith(("queued", "paused")):
                continue
            key = f"{name}@{checkpoint_step(name)}"
            if attempts.get(key, 0) >= MAX_RESUME_ATTEMPTS:
                print(f"NEEDS ATTENTION: {name} ({st}) died {attempts[key]} times after resuming from {key}; "
                      f"see logs/train-{name}-*.out")
                continue
            if free_gb < MIN_FREE_GB or free_files < MIN_FREE_FILES:
                print(f"NEEDS ATTENTION: not resuming {name} ({st}): {free_gb:.0f} GB and {free_files} files free "
                      f"(need {MIN_FREE_GB} GB and {MIN_FREE_FILES})")
                continue
            if args.dry_run:
                print(f"would resume {name} ({st}) from {key}")
                continue
            run = runs[name]
            job = sbatch([f"--job-name=train-{name}", "slurm/train.sbatch", run["config"], "--set", *run["overrides"]])
            attempts[key] = attempts.get(key, 0) + 1
            print(f"resumed {name} ({st}) from {key}: job {job}")
            with open(record, "a") as f:
                f.write(json.dumps({"run": name, "stage": stage, "method": run["method"], "lr": run["lr"], "c": run["c"],
                                    "weight": run["weight"], "seed": run["seed"], "config": run["config"],
                                    "overrides": run["overrides"], "describe": describe_run(run["cfg"]), "job": job,
                                    "pack": None, "resumed_from": key,
                                    "submitted": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
        if not args.dry_run:
            attempts_file.parent.mkdir(parents=True, exist_ok=True)
            attempts_file.write_text(json.dumps(attempts, indent=1) + "\n")
        return

    if args.cmd == "prune":   # snapshot weights are only needed until every evaluation of them exists
        keep = manifest.get("keep_snapshots") or {}   # {method: [steps]} kept for later experiments
        for name in runs:
            for model in exports(name):
                if "@" not in model or step_of(model) in keep.get(runs[name]["method"], []):
                    continue
                if all(eval_done(model, a) for a in eval_jobs(manifest, final=False, step=step_of(model))):
                    path = checkpoint_dir(model)
                    weights = [f for f in path.iterdir() if f.suffix == ".safetensors"]
                    if weights:
                        print(f"{'would delete' if args.dry_run else 'deleting'} weights of {model}")
                        if not args.dry_run:
                            for f in weights:
                                f.unlink()
                            shutil.rmtree(path / "adapter", ignore_errors=True)


if __name__ == "__main__":
    main()
