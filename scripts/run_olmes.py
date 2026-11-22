"""Run the OLMo 2 OLMES suites on a model from configs/models/registry.yaml, or
on a finished training run by its name (checkpoints/<run>/final).

    source envs/olmes/activate.sh
    python scripts/run_olmes.py base                    # base-model protocol (gen + mc groups)
    python scripts/run_olmes.py instruct --group instruct   # post-trained suite (chat template)
    python scripts/run_olmes.py sft --group mc          # core_9mcqa + mmlu:mc
    python scripts/run_olmes.py base --group mc --full   # every instance, no 1000 cap
    python scripts/run_olmes.py base --limit 2 --batch-size 1 --out /tmp/check   # CPU check

Each suite writes results/olmes/<model>/<suite>/ (OLMES metrics, per-instance
predictions, run_info.json). Suites that already have metrics.json are skipped.
"""

import argparse
import datetime
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # ckallm isn't installed in the OLMES env

from ckallm.benchmarks.olmes import (OLMES_CONFIG, OLMES_RESULTS, REGISTRY,  # noqa: E402
                                     launch_args, load_yaml, model_entry, suite_dir)


def gpu_name() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True)
    return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None


def git_commit() -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else "uncommitted"


def olmes_commit() -> str:
    text = (ROOT / "envs" / "olmes" / "pyproject.toml").read_text()
    return re.search(r'^ai2-olmes = .*rev = "([0-9a-f]{40})"', text, re.M).group(1)


def main():
    cfg = load_yaml(OLMES_CONFIG)
    groups = cfg["groups"]
    p = argparse.ArgumentParser()
    p.add_argument("model", help="entry in configs/models/registry.yaml, or a training run name")
    p.add_argument("--group", choices=sorted(groups), action="append", help="suite group(s); default: default_groups in olmes.yaml")
    p.add_argument("--suites", nargs="+", help="explicit OLMES suites/tasks instead of groups")
    p.add_argument("--limit", type=int, help="instances per task (pipeline checks only)")
    p.add_argument("--seed", type=int, help="override OLMES's random subsample seed (default 1234)")
    p.add_argument("--full", action="store_true",
                   help="every instance instead of OLMES's 1000-instance subsamples "
                        "(its own ::olmes:full suites reference undefined tasks)")
    p.add_argument("--batch-size", help="default from configs/benchmarks/olmes.yaml")
    p.add_argument("--out", type=Path, default=OLMES_RESULTS)
    p.add_argument("--force", action="store_true", help="rerun suites that already have results")
    p.add_argument("--parallel", type=int, default=1,
                   help="suites evaluated at once on the GPU (each its own OLMES process; a 1B model "
                        "leaves most of the GPU idle, so 3 cut a model's evaluation time)")
    args = p.parse_args()

    try:
        entry = model_entry(args.model)
    except KeyError as e:
        p.error(str(e))
    if args.full and args.limit:
        p.error("--full and --limit are exclusive")
    if args.limit == 1:
        p.error("OLMES reads --limit 1 as the fraction 1.0, i.e. every instance; use 2 or more")
    suites = args.suites or [s for g in (args.group or cfg["default_groups"]) for s in groups[g]]
    group_of = {s: g for g, ss in groups.items() for s in ss}
    args.out = args.out.resolve()  # OLMES runs with cwd=<suite dir>
    gpu = gpu_name()

    # Several OLMES processes share the GPU: without expandable segments, PyTorch's cache
    # fragmented until generation suites ran out of memory (2026-11-17: 60 GB reserved, unused).
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    parallel = max(1, args.parallel)

    def run_suite(suite: str) -> str | None:
        """Evaluate one suite; returns an error message or None."""
        out = suite_dir(args.model, suite, args.seed, args.full, root=args.out)
        if (out / "metrics.json").exists() and not args.force:
            print(f"skip {suite}: {out}/metrics.json exists", flush=True)
            return None
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "oe_eval.launch",
               *launch_args(args.model, suite, out, limit=10**9 if args.full else args.limit, seed=args.seed,
                            batch_size=(args.batch_size or cfg.get("task_batch_size", {}).get(suite)
                                        or cfg.get("group_batch_size", {}).get(group_of.get(suite))),
                            gpus=1 if gpu else 0)]
        print(" ".join(cmd), flush=True)
        log = open(out / "olmes.log", "a") if parallel > 1 else None   # parallel runs: one log each
        start = datetime.datetime.now()
        rc = subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, env=env).returncode if log \
            else subprocess.run(cmd, cwd=out, env=env).returncode
        # OLMES's launcher always saves raw requests (it forwards "false" to a
        # type=bool flag); they are ~1 GB per model and fully regenerable.
        for f in out.glob("*-requests.jsonl"):
            f.unlink()
        info = {
            "model": args.model, "registry_entry": entry, "suite": suite,
            "limit": args.limit, "seed": args.seed, "full": args.full, "returncode": rc, "command": cmd,
            "olmes_commit": olmes_commit(), "code_commit": git_commit(),
            "host": socket.gethostname(), "gpu": gpu, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "start": start.isoformat(timespec="seconds"),
            "end": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        (out / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
        if rc != 0 or not (out / "metrics.json").exists():
            return f"OLMES failed on {suite} (exit {rc}); see {out}"
        print(f"done {suite} -> {out}", flush=True)
        return None

    # Longest suites first, so parallel workers finish together.
    longest = ["ifeval::tulu", "mmlu:mc::olmes", "triviaqa::olmes", "hellaswag:rc::olmes", "gsm8k::tulu"]
    suites = sorted(suites, key=lambda s: longest.index(s) if s in longest else len(longest))
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        errors = [e for e in pool.map(run_suite, suites) if e]
    # A suite that ran out of GPU memory while sharing it gets one more try on its own.
    oom = [s for s in suites if not (suite_dir(args.model, s, args.seed, args.full, root=args.out) / "metrics.json").exists()
           and "OutOfMemoryError" in (suite_dir(args.model, s, args.seed, args.full, root=args.out) / "olmes.log").read_text(errors="replace")
           if (suite_dir(args.model, s, args.seed, args.full, root=args.out) / "olmes.log").exists()]
    if parallel > 1 and oom:
        print(f"re-running alone after running out of GPU memory: {', '.join(oom)}", flush=True)
        parallel = 1
        retried = {s: run_suite(s) for s in oom}
        errors = [e for e in errors if not any(f"on {s} " in e for s in oom)] + [e for e in retried.values() if e]
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
