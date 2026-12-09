#!/bin/bash
# Train one config; arguments go to scripts/train.py. Submit from the repo root:
#   sbatch slurm/train.sbatch configs/train/cka.yaml
#   sbatch slurm/train.sbatch configs/train/cka.yaml --set seed=1
# Resubmitting the same command resumes from the run's latest checkpoint.
# Runs longer than the time limit continue on their own: 15 minutes before the
# limit Slurm signals the job, the trainer checkpoints after its current step
# and exits with code 75, and this script resubmits the same command.
# Prepare the dataset first (scripts/prepare_data.py): jobs run offline.
#SBATCH --job-name=train
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1           # one GPU type for every method: kernels differ across hardware
#SBATCH --cpus-per-task=6       # gpu_h200 allows at most 6 CPUs per GPU (2026-11)
#SBATCH --mem=96G
#SBATCH --time=13:00:00         # 2026-12-09: was 24 h; shorter chunks backfill into the H200 queue (PI jobs outrank
                                # the course account by 2x), and an SFT epoch takes ~10.5 h; longer runs chain
#SBATCH --signal=B:USR1@900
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

python scripts/train.py "$@" &
pid=$!
trap 'echo "$(date): time limit near; asking the trainer to checkpoint"; kill -USR1 $pid 2>/dev/null || true' USR1
rc=0
wait $pid || rc=$?
while kill -0 $pid 2>/dev/null; do   # the trap interrupted `wait`; the trainer is still saving
    rc=0
    wait $pid || rc=$?
done
if [ "$rc" -eq 75 ]; then
    echo "$(date): checkpointed before the time limit; resubmitting to continue"
    sbatch --job-name="$SLURM_JOB_NAME" slurm/train.sbatch "$@"
    exit 0
fi
exit $rc
