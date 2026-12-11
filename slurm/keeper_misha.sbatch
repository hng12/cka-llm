#!/bin/bash
# Keeper for the Misha checkout (2026-12-09). Use this one here, never slurm/keeper.sbatch: this
# checkout has no checkpoints of the runs trained on Bouchet, so that keeper's `resume` would
# relaunch every run in results/experiments/main/submissions.jsonl from step 0 and its
# scripts/report.py call would rewrite the main report from an empty checkpoints/.
# This one only looks after what was launched here: it submits missing or failed evaluations
# (final models' held-out group included), deletes the weights of evaluated snapshots, relaunches
# died runs of the repetition experiment (every run in its record is trained here), and resubmits
# itself every half hour while any training or evaluation job of the two experiments is alive.
# Tiers: training jobs run on the lab's priority tier (slurm/train.sbatch: qos_nmi, never
# preempted; the lab may hold 18 GPUs there at once, one user 12). Evaluation jobs start on the
# default tier, where an H100 is rarely free; slurm/tier_evals.sh keeps a set number of them
# (logs/keeper-eval-slots, default 1) running on the priority tier and chains the next ones
# behind those, most urgent first.
# A main-experiment run whose job died is reported, not relaunched: resubmit it by hand with
#   python scripts/experiment.py configs/experiments/cka_main.yaml submit <its stage>
# Lines with NEEDS ATTENTION in logs/keeper-misha.log want a person.
#   sbatch slurm/keeper_misha.sbatch
#SBATCH --job-name=keeper-misha
#SBATCH --partition=devel
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --output=/dev/null

set -o pipefail
cd "$SLURM_SUBMIT_DIR"
exec >>logs/keeper-misha.log 2>&1
unset LD_LIBRARY_PATH container $(compgen -v | grep -E '^(APPTAINER|SINGULARITY)_') || true
echo "=== keeper job $SLURM_JOB_ID"
date
source env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
DIP=configs/experiments/dip.yaml
MAIN=configs/experiments/cka_main.yaml
MAIN_STAGES="seeds_pt seeds_kl seeds_replay dynamic final"   # the main-experiment stages launched from this checkout
for m in $DIP $MAIN; do
    python scripts/experiment.py $m evaluate
    python scripts/experiment.py $m prune
done
python scripts/experiment.py $DIP resume
python scripts/experiment.py $DIP list
for s in $MAIN_STAGES; do
    # stage IV (`final`): its seed-0 runs are the curve runs on Bouchet, not launched here
    python scripts/experiment.py $MAIN list $s | grep "^main-" | { [ $s = final ] && grep -v -e "-s0 " || cat; } \
        | while read -r name _ state rest; do
        echo "$name $state $rest" | cut -c1-110
        # runs listed in logs/keeper-paused were cancelled on purpose (their last checkpoint is kept)
        grep -q -x "$name" logs/keeper-paused 2>/dev/null && continue
        case "$state" in stopped|not) echo "NEEDS ATTENTION: $name has no job (see logs/train-$name-*.out)";; esac
    done
done
bash slurm/tier_evals.sh
if [ -f HOLD ]; then echo "HOLD exists: not rescheduling"; exit 0; fi
if squeue -u "$USER" -h -o %j | grep -q -E '^(train|olmes)-(dip|main)-'; then
    sbatch --begin=now+30minutes slurm/keeper_misha.sbatch
else
    echo "no training or evaluation job of the two experiments is left: not rescheduling"
fi
