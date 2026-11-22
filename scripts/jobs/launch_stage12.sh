#!/bin/bash
# Launch stages I (noise floor) and II (learning rate) of configs/experiments/cka_main.yaml, once,
# as soon as lambda_ref exists. Every calibration job calls this; a lock makes exactly one submit.
# If the submission fails (e.g. an implausible lambda_ref), the lock stays: nothing launches
# until a person has looked (remove the lock directory and rerun).
set -eo pipefail
out=results/experiments/main
mkdir -p "$out"
if ! mkdir "$out/launch-stage12.lock" 2>/dev/null; then
    echo "stages I-II already launched or launching ($out/launch-stage12.lock exists)"
    exit 0
fi
python scripts/experiment.py configs/experiments/cka_main.yaml submit noise_floor lr 2>&1 | tee "$out/launch-stage12.log"
# Keep evaluations and the report current from now on (resubmits itself every 4 h while needed).
sbatch --begin=now+4hours slurm/keeper.sbatch
