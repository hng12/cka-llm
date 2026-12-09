#!/bin/bash
# Before the replay baselines for cka_pt (configs/train/replay.yaml and kl_pt.yaml, 2026-12-05):
#   sbatch --job-name=replay-setup slurm/gpu.sbatch bash scripts/jobs/replay_setup.sh
# 1. At the base model kl_pt's anchor must be exactly 0 (replay's cross-entropy is not an anchor).
# 2. lambda_ref for both at the pilot SFT student, measured exactly like the other arms'
#    (scripts/jobs/calibrate_lambda.sh); cka_pt.yaml alongside must reproduce its 7.83.
# 3. 30 training steps of each on the real data: the pipeline end to end, speed and memory;
#    the run directories are deleted afterwards.
set -eo pipefail
C="configs/train/cka_pt.yaml configs/train/replay.yaml configs/train/kl_pt.yaml"
run() { local out=$1; shift; [ -f "$out" ] || python scripts/calibrate_lambda.py "$@" --out "$out"; }
run results/calibration/grad_ratio_base_replay.json --student base --configs $C --steps 1
run results/calibration/grad_ratio_lam-sft-s0_replay.json --student lam-sft-s0 --configs $C --steps 16 --skip-steps 1000
for m in replay kl_pt; do
    rm -rf checkpoints/smoke-$m
    python scripts/train.py configs/train/$m.yaml --set run_name=smoke-$m loggers=[] train.max_steps=30 \
        checkpoint.every=0 diagnostics.grad_norms_every=10 resume=false
    python - "checkpoints/smoke-$m/metrics.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
train = [r for r in rows if "s_per_step" in r]
print("s_per_step (last 5 logged):", [round(r["s_per_step"], 2) for r in train[-5:]])
print("peak memory:", [{k: v for k, v in r.items() if k.startswith("mem/")} for r in rows if any(k.startswith("mem/") for k in r)][-1:])
print("last eval:", {k: v for k, v in [r for r in rows if any(k.startswith("val/") for k in r)][-1].items() if k.startswith("val/")})
PY
    rm -rf checkpoints/smoke-$m
done
