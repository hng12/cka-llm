#!/bin/bash
# Before the pretraining-text anchor runs (configs/train/cka_pt.yaml, 2026-12-04), once the C4
# anchor data is tokenised (slurm/prepare_data.sbatch configs/data/c4_train.yaml):
#   sbatch --job-name=cka-pt-setup slurm/gpu.sbatch bash scripts/jobs/cka_pt_setup.sh
# 1. At the base model every anchor must be exactly 0 (student == teacher).
# 2. lambda_ref for cka_pt at the pilot SFT student, measured exactly like the other arms'
#    (scripts/jobs/calibrate_lambda.sh); cka.yaml alongside must reproduce its 5.49.
# 3. 30 training steps of cka_pt on the real data: the pipeline end to end, speed and memory;
#    the run directory is deleted afterwards.
set -eo pipefail
C="configs/train/cka.yaml configs/train/cka_pt.yaml"
run() { local out=$1; shift; [ -f "$out" ] || python scripts/calibrate_lambda.py "$@" --out "$out"; }
run results/calibration/grad_ratio_base_cka_pt.json --student base --configs $C --steps 1
run results/calibration/grad_ratio_lam-sft-s0_cka_pt.json --student lam-sft-s0 --configs $C --steps 16 --skip-steps 1000
rm -rf checkpoints/smoke-cka_pt
python scripts/train.py configs/train/cka_pt.yaml --set run_name=smoke-cka_pt loggers=[] train.max_steps=30 \
    checkpoint.every=0 diagnostics.grad_norms_every=10 resume=false
python - <<'PY'
import json
rows = [json.loads(l) for l in open("checkpoints/smoke-cka_pt/metrics.jsonl")]
train = [r for r in rows if "s_per_step" in r]
print("s_per_step (last 5 logged):", [round(r["s_per_step"], 2) for r in train[-5:]])
print("peak memory:", {k: v for k, v in rows[-1].items() if k.startswith("mem/")} or [r for r in rows if any(k.startswith("mem/") for k in r)][-1:])
print("last eval:", {k: v for k, v in [r for r in rows if any(k.startswith("val/") for k in r)][-1].items() if k.startswith("val/")})
PY
rm -rf checkpoints/smoke-cka_pt
