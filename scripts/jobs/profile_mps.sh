#!/bin/bash
# Does NVIDIA MPS (true concurrency for processes sharing a GPU) raise the packing gain?
# The CKA pair of scripts/jobs/profile_packing.sh, under an MPS daemon started inside the job:
#   sbatch -p gpu_devel --gpus=h200:1 --time=1:00:00 --job-name=dev-mps slurm/gpu.sbatch bash scripts/jobs/profile_mps.sh
# -> results/packing_mps.json (compare with results/packing.json)
set -eo pipefail
which nvidia-cuda-mps-control || { echo "no MPS control binary on $(hostname)"; exit 1; }
export CUDA_MPS_PIPE_DIRECTORY=/tmp/$USER-mps-$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/$USER-mps-$SLURM_JOB_ID/log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control || true' EXIT
mkdir -p logs/profile-mps
common='["loggers=[]", "train.max_steps=30", "eval.every=0", "eval.at_start=false", "eval.max_batches=1", "diagnostics.drift=false", "checkpoint.every=0", "auto_eval=null", "checkpoint.snapshot_every_epochs=null"]'
python - "$common" <<'PY'
import json, sys
common = json.loads(sys.argv[1])
runs = [{"name": f"prof-mps-cka-{s}", "args": ["configs/train/cka.yaml", "--set", f"seed={i}", f"run_name=prof-mps-cka-{s}", *common]}
        for i, s in enumerate(["a", "b"])]
open("logs/profile-mps/pair.json", "w").write(json.dumps({"runs": runs}))
PY
python scripts/train_pack.py logs/profile-mps/pair.json
python - <<'PY'
import json, pathlib, statistics
def rate(run):
    rows = [json.loads(l) for l in (pathlib.Path("checkpoints") / run / "metrics.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "tokens_per_s" in r and r["step"] > 10]
    return {"tokens_per_s": statistics.mean(r["tokens_per_s"] for r in rows),
            "s_per_step": statistics.mean(r["s_per_step"] for r in rows),
            "max_reserved_gb": max(r.get("mem/max_reserved_gb", 0) for r in rows)}
out = {k: rate(k) for k in ("prof-mps-cka-a", "prof-mps-cka-b")}
solo = json.loads(pathlib.Path("results/packing.json").read_text())["prof-cka-solo"] if pathlib.Path("results/packing.json").exists() else None
if solo:
    out["cka_pair_gain_mps"] = (out["prof-mps-cka-a"]["tokens_per_s"] + out["prof-mps-cka-b"]["tokens_per_s"]) / solo["tokens_per_s"]
pathlib.Path("results/packing_mps.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
PY
rm -rf checkpoints/prof-mps-*
