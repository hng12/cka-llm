#!/bin/bash
# Several training runs on one H200 (scripts/train_pack.py); submit from the repo root:
#   sbatch --job-name=pack-<name> slurm/train_pack.sbatch results/experiments/main/packs/<name>.json
# 15 minutes before the time limit every run checkpoints; the pack resubmits
# itself until every run has finished (finished runs return at once).
#SBATCH --job-name=pack
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=6       # gpu_h200 allows at most 6 CPUs per GPU (2026-11)
#SBATCH --mem=160G              # ~60 GB host RAM per run while it writes a checkpoint
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true

source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${used:-0}" -gt 2000 ]; then
    echo "GPU on $(hostname) already has ${used} MiB in use; resubmit with --exclude=$(hostname)" >&2
    exit 3
fi

python scripts/train_pack.py "$1" &
pid=$!
trap 'echo "$(date): time limit near; asking every run to checkpoint"; kill -USR1 $pid 2>/dev/null || true' USR1
rc=0
wait $pid || rc=$?
while kill -0 $pid 2>/dev/null; do   # the trap interrupted `wait`; runs are still saving
    rc=0
    wait $pid || rc=$?
done
if [ "$rc" -eq 75 ]; then
    echo "$(date): runs checkpointed before the time limit; resubmitting the pack"
    sbatch --job-name="$SLURM_JOB_NAME" slurm/train_pack.sbatch "$1"
    exit 0
fi
exit $rc
