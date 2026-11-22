#!/bin/bash
# The packing profile, then the exact-resume check, in one job (gpu_devel takes one job per user):
#   sbatch -p gpu_devel --gpus=h200:1 --time=4:00:00 --job-name=dev-checks slurm/gpu.sbatch bash scripts/jobs/devel_checks.sh
set -eo pipefail
bash scripts/jobs/profile_packing.sh
bash scripts/jobs/check_resume.sh
