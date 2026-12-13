#!/bin/bash
# Short GPU smoke tests of every arm and of the run machinery, before any
# expensive run (experimental plan, section 12). Run in a GPU job:
#   sbatch --job-name=smoke slurm/gpu.sbatch bash scripts/gpu_smoke.sh
# Writes results/checks/smoke.json and results/checks/determinism.json; deletes the
# smoke checkpoints afterwards except smoke-autoeval (its OLMES job reads it).
set -eo pipefail
out=results/checks
mkdir -p "$out"
common=(loggers=[] checkpoint.snapshot_every_epochs=0.02 diagnostics.grad_norms_every=2 train.max_steps=6)

# 1. Every arm trains, evaluates (dev/test halves, C4), snapshots, checkpoints and exports.
for m in sft mse cka cka_mid cka_ema; do
    python scripts/train.py configs/train/$m.yaml --smoke --set run_name=smoke-$m "${common[@]}"
done

# 2. Time-limit path: SIGUSR1 mid-run -> checkpoint + exit 75 -> rerun resumes; compare with
#    an uninterrupted run (deterministic kernels, so losses must match exactly).
sig=(loggers=[] train.max_steps=12 determinism.algorithms=true checkpoint.every=0)
python scripts/train.py configs/train/cka_ema.yaml --smoke --set run_name=smoke-ref "${sig[@]}"
python scripts/train.py configs/train/cka_ema.yaml --smoke --set run_name=smoke-signal "${sig[@]}" &
pid=$!
until grep -q '"step": 4,' checkpoints/smoke-signal/metrics.jsonl 2>/dev/null; do sleep 1; done
kill -USR1 $pid
rc=0; wait $pid || rc=$?
echo "exit code after SIGUSR1: $rc (expected 75)"
test "$rc" -eq 75
python scripts/train.py configs/train/cka_ema.yaml --smoke --set run_name=smoke-signal "${sig[@]}"

# 3. Automatic evaluation from inside a job: a snapshot and the final export each submit an
#    OLMES job (4 ARC-Challenge instances, results under logs/olmes-smoke).
python scripts/train.py configs/train/cka.yaml --smoke --set run_name=smoke-autoeval "${common[@]}" \
    'auto_eval={"jobs": ["--suites arc_challenge:mc::olmes --limit 4 --out logs/olmes-smoke"]}'

python - <<'PY'
import json, pathlib
root = pathlib.Path("checkpoints")
def rows(run):
    return [json.loads(l) for l in (root / run / "metrics.jsonl").read_text().splitlines()]
summary = {}
for m in ["sft", "mse", "cka", "cka_mid", "cka_ema"]:
    r = rows(f"smoke-{m}")
    train = [x for x in r if "train/ce" in x]
    evals = [x for x in r if "val/train/ce" in x]
    summary[m] = {
        "step1": {k: v for k, v in train[0].items() if k.startswith(("train/", "grad/"))},
        "last": {k: v for k, v in train[-1].items() if k.startswith(("train/", "grad/", "mem/", "s_per_step", "tokens_per_s"))},
        "eval_last": {k: v for k, v in evals[-1].items() if k.startswith(("val/", "dev/", "test/", "drift/cka_mean", "drift_teacher/cka_mean"))},
        "snapshots": sorted(p.name for p in (root / f"smoke-{m}" / "snapshots").iterdir()),
        "final": (root / f"smoke-{m}" / "final" / "ckallm_run.json").exists(),
    }
ref = {x["step"]: x for x in rows("smoke-ref") if "train/ce" in x}
sig = {x["step"]: x for x in rows("smoke-signal") if "train/ce" in x}
summary["resume_after_signal"] = {
    "stopped_at": [x["event"] for x in rows("smoke-signal") if "event" in x],
    "max_abs_diff": {k: max(abs(ref[s][k] - sig[s][k]) for s in ref) for k in ("train/ce", "train/cka", "lr")}}
summary["autoeval_jobs"] = [json.loads(l) for l in (root / "smoke-autoeval" / "evals.jsonl").read_text().splitlines()]
pathlib.Path("results/checks/smoke.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
PY

# 4. Determinism, lambda = 0 vs SFT, zero-at-init and CKA precision on the real model.
python scripts/check_determinism.py --out results/checks/determinism.json

for m in sft mse cka cka_mid cka_ema ref signal; do rm -rf checkpoints/smoke-$m; done
echo "smoke tests passed"
