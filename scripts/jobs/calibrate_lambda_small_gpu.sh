#!/bin/bash
# scripts/jobs/calibrate_lambda.sh on a 48 GB GPU (4-sequence micro-batches; same step gradients):
#   sbatch -p gpu --gpus=l40s:1 --mem=64G --job-name=calibrate-l40s slurm/gpu.sbatch bash scripts/jobs/calibrate_lambda_small_gpu.sh
MICRO="--micro 4" bash scripts/jobs/calibrate_lambda.sh
