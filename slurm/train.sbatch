#!/bin/bash
# Train one config; arguments go to scripts/train.py. Submit from the repo root:
#   sbatch slurm/train.sbatch configs/train/cka.yaml
#   sbatch slurm/train.sbatch configs/train/cka.yaml --set seed=1
# Resubmitting the same command resumes from the run's latest checkpoint.
# Prepare the dataset first (scripts/prepare_data.py): jobs run offline.
#SBATCH --job-name=train
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1           # one GPU type for every method: kernels differ across hardware
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
# Jobs submitted from the Claude Code container inherit its environment.
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true

source env.sh                   # training env (.venv)
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt 2000 ]; then
    echo "GPU on $(hostname) already has ${used} MiB in use; resubmit with --exclude=$(hostname)" >&2
    exit 3
fi
python scripts/train.py "$@"
