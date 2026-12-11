#!/bin/bash
# OLMES benchmarks for one model in configs/models/registry.yaml, or a finished
# training run by name (checkpoints/<run>/final); arguments go to
# scripts/run_olmes.py. Submit from the repo root:
#   sbatch slurm/run_olmes.sbatch base                    # all suite groups
#   sbatch slurm/run_olmes.sbatch sft --group mc
#   sbatch slurm/run_olmes.sbatch base --group mc --full
# Finished suites are skipped, so resubmitting the same command resumes a run.
#SBATCH --job-name=olmes
#SBATCH --partition=gpu   # Misha (2026-12-09); on Bouchet: gpu_h100
#SBATCH --gpus=h100:1   # one GPU type for every model: kernels differ across hardware
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3:00:00   # 2026-12-09: was 12 h; the longest of 156 jobs took 1 h 21 min, and short jobs backfill
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
# Jobs submitted from the Claude Code container inherit its environment.
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true

source envs/olmes/activate.sh
# Weights and all eval data are pre-cached (download_model.py, prepare_olmes_data.py).
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Some nodes have handed out GPUs still holding ~72 GB from another process
# (a1127u05n01, 2026-10-19); fail fast instead of OOMing mid-task.
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt 2000 ]; then
    echo "GPU on $(hostname) already has ${used} MiB in use; resubmit with --exclude=$(hostname)" >&2
    exit 3
fi
python -W ignore scripts/run_olmes.py "$@"
