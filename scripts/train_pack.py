"""Train several runs at once on one GPU (one Slurm GPU request).

    sbatch --job-name=pack-<name> slurm/train_pack.sbatch results/experiments/main/packs/<name>.json

A pack file is {"runs": [{"name": <run_name>, "args": [<config>, "--set", ...]}, ...]}
(scripts/experiment.py writes them). Each run is its own scripts/train.py
process with its own log (logs/train-<run>-<job>.out), a share of the GPU's
memory (CKALLM_GPU_MEMORY_FRACTION = 0.95 / runs) and of the CPUs. A single
1B-parameter run leaves most of an H200 idle (~18% of peak bf16 throughput);
packed runs share it. Packing changes no training setting and no numerics. A
30-step profile measured 1.21x the throughput for two CKA runs, but full runs
showed no gain (`packing:` in configs/experiments/cka_main.yaml), so the main
experiment gives every run its own GPU since 2026-11-18.

SIGUSR1/SIGTERM (Slurm's time-limit warning) are forwarded to every run, which
checkpoints after its current step and exits with 75. The pack then exits 75
if any run still has work left (slurm/train_pack.sbatch resubmits the pack;
finished runs return at once), 1 if a run failed (recorded in
<pack>.state.json and not restarted), else 0.
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ckallm.paths import CHECKPOINTS, ROOT

EXIT_RESUBMIT = 75
EXIT_HELD = 76   # a run stopped because ROOT/HOLD exists: not resubmitted, not a failure
OOM_RETRIES = 2  # a run that ran out of GPU memory resumes from its checkpoint this often
OOM_MARKERS = ("OutOfMemoryError", "CUDA out of memory")


def ran_out_of_memory(name: str, job: str | None = None) -> bool:
    """Whether the run's log (of `job`, else its latest) ends in a CUDA out-of-memory error."""
    logs = sorted((ROOT / "logs").glob(f"train-{name}-{job or '*'}.out"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return False
    tail = logs[-1].read_bytes()[-20000:].decode(errors="replace")
    return any(m in tail for m in OOM_MARKERS)


def finished(name: str) -> bool:
    return (CHECKPOINTS / name / "final" / "ckallm_run.json").exists()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pack", type=Path)
    args = p.parse_args()
    pack = json.loads(args.pack.read_text())
    state_path = args.pack.with_suffix(".state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"failed": {}, "history": []}

    if (ROOT / "HOLD").exists():
        print("HOLD exists: not starting (delete it and resubmit to continue)", flush=True)
        sys.exit(EXIT_HELD)
    # Runs that failed only because they ran out of GPU memory resume from their checkpoint.
    retries = state.setdefault("oom_retries", {})
    for name in list(state["failed"]):
        if ran_out_of_memory(name, state["failed"][name].get("job")) and retries.get(name, 0) < OOM_RETRIES:
            retries[name] = retries.get(name, 0) + 1
            print(f"{name} ran out of GPU memory; retry {retries[name]}/{OOM_RETRIES} from its checkpoint", flush=True)
            del state["failed"][name]
    todo = [r for r in pack["runs"] if not finished(r["name"]) and r["name"] not in state["failed"]]
    if not todo:
        print("nothing to do: every run is finished or failed", flush=True)
        sys.exit(1 if state["failed"] else 0)

    job = os.environ.get("SLURM_JOB_ID", "local")
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    env = {**os.environ, "CKALLM_GPU_MEMORY_FRACTION": f"{0.95 / len(todo):.3f}",
           "CKALLM_RUNS_PER_GPU": str(len(todo)), "OMP_NUM_THREADS": str(max(1, cpus // len(todo)))}
    procs = {}
    for i, run in enumerate(todo):
        (ROOT / "logs").mkdir(exist_ok=True)
        log = open(ROOT / "logs" / f"train-{run['name']}-{job}.out", "a")
        script = os.environ.get("CKALLM_TRAIN_SCRIPT", "scripts/train.py")   # tests substitute a stand-in
        procs[run["name"]] = subprocess.Popen([sys.executable, script, *run["args"]], cwd=ROOT,
                                              stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"{datetime.datetime.now():%H:%M:%S} started {run['name']} (pid {procs[run['name']].pid}, "
              f"log logs/train-{run['name']}-{job}.out)", flush=True)
        if i + 1 < len(todo):
            time.sleep(float(os.environ.get("CKALLM_PACK_STAGGER", 20)))   # stagger model loading

    def forward(signum, frame):
        print(f"{datetime.datetime.now():%H:%M:%S} {signal.Signals(signum).name}: asking every run to checkpoint",
              flush=True)
        for proc in procs.values():
            if proc.poll() is None:
                proc.send_signal(signal.SIGUSR1)
    signal.signal(signal.SIGUSR1, forward)
    signal.signal(signal.SIGTERM, forward)

    codes = {}
    while len(codes) < len(procs):
        for name, proc in procs.items():
            if name not in codes and proc.poll() is not None:
                codes[name] = proc.returncode
                print(f"{datetime.datetime.now():%H:%M:%S} {name} exited with {proc.returncode}", flush=True)
        time.sleep(float(os.environ.get("CKALLM_PACK_POLL", 5)))

    for name, code in codes.items():
        if code not in (0, EXIT_RESUBMIT, EXIT_HELD):
            state["failed"][name] = {"code": code, "job": job, "time": datetime.datetime.now().isoformat(timespec="seconds")}
    state["history"].append({"job": job, "codes": codes, "time": datetime.datetime.now().isoformat(timespec="seconds")})
    state_path.write_text(json.dumps(state, indent=1) + "\n")
    if (ROOT / "HOLD").exists():
        print("HOLD exists: not resubmitting", flush=True)
        sys.exit(EXIT_HELD)
    oom = [n for n, c in codes.items() if c not in (0, EXIT_RESUBMIT, EXIT_HELD) and ran_out_of_memory(n, job)
           and state.get("oom_retries", {}).get(n, 0) < OOM_RETRIES]
    if any(code == EXIT_RESUBMIT for code in codes.values()) or oom:
        sys.exit(EXIT_RESUBMIT)
    sys.exit(1 if any(code not in (0, EXIT_HELD) for code in codes.values()) else 0)


if __name__ == "__main__":
    main()
