#!/bin/bash
# Keeps an experiment's evaluations and report current without anyone logged in:
# submits missing evaluations (failed auto-evaluations get one retry), deletes the weights of
# snapshots whose evaluations all exist (the shared disk is nearly full), regenerates
# results/experiments/main/report.md (and the pilot's), then resubmits itself every
# 4 hours while any run is unfinished. It never launches new runs, but relaunches launched runs
# whose job died (from their latest checkpoint; at most twice from the same checkpoint, never
# under HOLD or with < 100 GB free): on 2026-11-24 a full disk killed 9 runs, which then sat idle
# for 6 days. Lines with NEEDS ATTENTION in logs/keeper-main-*.out want a person.
#   sbatch slurm/keeper.sbatch
#SBATCH --job-name=keeper-main
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x-%j.out

set -o pipefail
cd "$SLURM_SUBMIT_DIR"
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true
source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
M=configs/experiments/cka_main.yaml
date
python scripts/experiment.py $M evaluate
python scripts/experiment.py $M resume
python scripts/experiment.py $M prune
python scripts/report.py $M > /dev/null && echo "report: results/experiments/main/report.md"
python scripts/report.py configs/sweeps/lambda.yaml > /dev/null && echo "pilot report: results/experiments/lam/report.md"
python scripts/experiment.py $M list
if [ -f HOLD ]; then echo "HOLD exists: not rescheduling"; exit 0; fi
if python scripts/experiment.py $M pending; then
    sbatch --begin=now+4hours slurm/keeper.sbatch
else
    echo "every run of $M is finished and evaluated: not rescheduling"
fi
