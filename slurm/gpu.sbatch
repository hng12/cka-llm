#!/bin/bash
# Run one command on an H200 in the training env (short GPU jobs: checks, calibration):
#   sbatch slurm/gpu.sbatch python scripts/calibrate_lambda.py --student lam-sft-s0 --configs ...
#   sbatch slurm/gpu.sbatch bash scripts/gpu_smoke.sh
#SBATCH --job-name=gpu
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true
source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$@"
