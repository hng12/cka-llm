#!/bin/bash
# Keeps the experiments' evaluations and report current without anyone logged in:
# submits missing evaluations (failed auto-evaluations get one retry), deletes the weights of
# snapshots whose evaluations all exist (the shared disk is nearly full), regenerates
# results/experiments/main/report.md (and the pilot's), then resubmits itself every
# 4 hours while any run is unfinished. It never launches new runs, but relaunches launched runs
# whose job died (from their latest checkpoint; at most twice from the same checkpoint, never
# under HOLD or with < 100 GB free): on 2026-11-24 a full disk killed 9 runs, which then sat idle
# for 6 days. On 2026-12-02 the shared cpsc4880 project space ran out of files (5M-file quota,
# filled by other users) and the keeper itself could not start (Slurm could not open its log), so
# Slurm now writes no file: the script appends to logs/keeper-main.log itself, carries on without a
# log when it cannot, and while fewer than 1,000 files are free only checks again every hour.
# Lines with NEEDS ATTENTION in logs/keeper-main.log want a person.
#   sbatch slurm/keeper.sbatch
#SBATCH --job-name=keeper-main
#SBATCH --partition=day
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=/dev/null

set -o pipefail
cd "$SLURM_SUBMIT_DIR"
exec >>logs/keeper-main.log 2>&1  # a failed redirection leaves the output in /dev/null and goes on
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true
echo "=== keeper job $SLURM_JOB_ID"
date
free=$(df --output=iavail . | tail -1 | tr -d ' ')
if [ "${free:-0}" -lt 1000 ]; then
    echo "NEEDS ATTENTION: ${free:-?} free files on the project disk (shared cpsc4880 file quota); checking again in 1 hour"
    [ -f HOLD ] || sbatch --begin=now+1hour slurm/keeper.sbatch
    exit 0
fi
source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
M=configs/experiments/cka_main.yaml
MANIFESTS="$M configs/experiments/dip.yaml"   # the repetition experiment (2026-12-08) is kept too
for m in $MANIFESTS; do
    python scripts/experiment.py $m evaluate
    python scripts/experiment.py $m resume
    python scripts/experiment.py $m prune
done
python scripts/report.py $M > /dev/null && echo "report: results/experiments/main/report.md"
python scripts/report.py configs/sweeps/lambda.yaml > /dev/null && echo "pilot report: results/experiments/lam/report.md"
for m in $MANIFESTS; do python scripts/experiment.py $m list; done
if [ -f HOLD ]; then echo "HOLD exists: not rescheduling"; exit 0; fi
pending=0
for m in $MANIFESTS; do python scripts/experiment.py $m pending && pending=1; done
if [ $pending = 1 ]; then
    sbatch --begin=now+4hours slurm/keeper.sbatch
else
    echo "every run of $MANIFESTS is finished and evaluated: not rescheduling"
fi
