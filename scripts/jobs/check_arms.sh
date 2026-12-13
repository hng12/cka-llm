#!/bin/bash
# Real-data check of the arms that have not trained in the main experiment before stage III
# (CKA-mid, MSE): each arm's exact manifest run (full mixture, real weights, its calibrated
# weight at c = 0.3, lr 3e-5), cut to 30 steps with no logging, snapshots or OLMES jobs.
# Checks: the anchor is 0 at step 0, losses and gradients finite, diagnostics recorded, memory
# and speed. Writes results/checks/arm_check.json and deletes the check runs.
#   sbatch -p gpu_devel --time=2:00:00 --job-name=check-arms slurm/gpu.sbatch bash scripts/jobs/check_arms.sh
set -eo pipefail
M=configs/experiments/cka_main.yaml
for arm in cka_mid mse; do
    mapfile -t args < <(python - "$M" "$arm" <<'PY'
import sys
from ckallm.experiments import load_manifest, make_run
run = make_run(load_manifest(sys.argv[1]), sys.argv[2], 3e-5, 0.3, 0)
print(run["config"]); print("--set"); print(*run["overrides"], sep="\n")
PY
)
    python scripts/train.py "${args[@]}" run_name=check-$arm train.max_steps=30 loggers=[] auto_eval=null \
        checkpoint.snapshot_every_epochs=0 checkpoint.every=0 diagnostics.grad_norms_every=10
done

python - <<'PY'
import json, math, pathlib
out = {}
for arm in ("cka_mid", "mse"):
    rows = [json.loads(l) for l in (pathlib.Path("checkpoints") / f"check-{arm}" / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in rows if "train/ce" in r]
    evals = [r for r in rows if "val/train/ce" in r]
    anchor = next(k.split("/")[1] for k in train[0] if k.startswith("train/") and k not in ("train/ce", "train/total"))
    numbers = [v for r in train for k, v in r.items() if isinstance(v, float)]
    out[arm] = {
        "anchor_loss": anchor,
        "step0_eval": {k: v for k, v in evals[0].items() if k.startswith(("val/", "drift/cka_mean"))},
        "final_eval": {k: v for k, v in evals[-1].items() if k.startswith(("val/", "drift/cka_mean"))},
        "step1": {k: v for k, v in train[0].items() if k.startswith(("train/", "grad"))},
        "last": {k: v for k, v in train[-1].items() if k.startswith(("train/", "grad", "mem/", "s_per_step", "lr"))},
        "grad_rows": sum("grad/ce" in r for r in train),
        "all_finite": all(math.isfinite(v) for v in numbers),
        "anchor_zero_at_step0": abs(evals[0].get(f"val/train/{anchor}", 1.0)) < 1e-6,
    }
pathlib.Path("results/checks/arm_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
PY
rm -rf checkpoints/check-cka_mid checkpoints/check-mse
