#!/bin/bash
# Profile training steps for several settings in one job (see scripts/profile_train.py):
#   sbatch slurm/profile_train.sbatch
#SBATCH --job-name=profile
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true
source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/profile_train.py configs/train/cka.yaml --steps 2
python scripts/profile_train.py configs/train/lora_cka.yaml --steps 2
python scripts/profile_train.py configs/train/cka_mid.yaml --steps 2
