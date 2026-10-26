#!/bin/bash
# Tokenise a dataset on CPUs; arguments go to scripts/prepare_data.py:
#   sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft.yaml
#   sbatch slurm/prepare_data.sbatch configs/data/tulu3_sft.yaml --set select.num_examples=100000
# Needs network on first use (downloads the raw dataset into .hf_cache).
#SBATCH --job-name=prepare-data
#SBATCH --partition=day
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true
source env.sh
export TOKENIZERS_PARALLELISM=false
python scripts/prepare_data.py "$@" --num-proc "$SLURM_CPUS_PER_TASK"
