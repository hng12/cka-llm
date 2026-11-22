#!/bin/bash
# Gradient-norm calibration of the regulariser weights (scripts/calibrate_lambda.py), then the
# launch of stages I-II (scripts/jobs/launch_stage12.sh). Each output is computed only if missing,
# so several queued copies of this job (different partitions) do the work once:
#   sbatch --job-name=calibrate slurm/gpu.sbatch bash scripts/jobs/calibrate_lambda.sh
#   MICRO="--micro 4" ... on a 48 GB GPU (same step gradients, smaller micro-batches)
set -eo pipefail
C="configs/train/cka.yaml configs/train/cka_mid.yaml configs/train/mse.yaml"
run() { local out=$1; shift; [ -f "$out" ] || python scripts/calibrate_lambda.py "$@" --out "$out"; }
run results/calibration/grad_ratio_base.json --student base --configs $C --steps 1 $MICRO
run results/calibration/grad_ratio_lam-sft-s0.json --student lam-sft-s0 --configs $C --steps 16 --skip-steps 1000 $MICRO
bash scripts/jobs/launch_stage12.sh
run results/calibration/grad_ratio_ai2-sft.json --student sft --configs $C --steps 8 --skip-steps 1000 $MICRO
