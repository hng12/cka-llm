#!/bin/bash
# Throughput of 1 vs 2 training runs sharing one H200 (real data, real configs, 30 steps each):
#   sbatch --job-name=profile-packing slurm/gpu.sbatch bash scripts/jobs/profile_packing.sh
# -> results/packing.json
if [ -f results/packing.json ] && [ -z "$FORCE" ]; then echo "results/packing.json exists (set FORCE=1 to redo)"; exit 0; fi
set -eo pipefail
mkdir -p logs/profile-packing
common='["loggers=[]", "train.max_steps=30", "eval.every=0", "eval.at_start=false", "eval.max_batches=1", "diagnostics.drift=false", "checkpoint.every=0", "auto_eval=null", "checkpoint.snapshot_every_epochs=null"]'
pack() {   # pack name, then "config:seed:run_name[:extra]"...
    local name=$1; shift
    python - "$name" "$common" "$@" <<'PY'
import json, sys
name, common, specs = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]
runs = []
for spec in specs:
    config, seed, run, *extra = spec.split(":")
    runs.append({"name": run, "args": [config, "--set", f"seed={seed}", f"run_name={run}", *common, *extra]})
open(f"logs/profile-packing/{name}.json", "w").write(json.dumps({"runs": runs}))
PY
    python scripts/train_pack.py logs/profile-packing/$name.json
}
pack cka1 configs/train/cka.yaml:0:prof-cka-solo
pack cka2 configs/train/cka.yaml:0:prof-cka-pair-a configs/train/cka.yaml:1:prof-cka-pair-b
pack sft1 configs/train/sft.yaml:0:prof-sft-solo
pack sft2 configs/train/sft.yaml:0:prof-sft-pair-a configs/train/sft.yaml:1:prof-sft-pair-b
pack cka-m32 configs/train/cka.yaml:0:prof-cka-m32:batch.micro_size=32 || echo "micro 32 failed (memory?)"

python - <<'PY'
import json, pathlib, statistics
def rate(run):
    p = pathlib.Path("checkpoints") / run / "metrics.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text().splitlines()]
    rows = [r for r in rows if "tokens_per_s" in r and r["step"] > 10]       # skip the first window
    mem = max((r.get("mem/max_reserved_gb", 0) for r in rows), default=None)
    return {"tokens_per_s": statistics.mean(r["tokens_per_s"] for r in rows),
            "s_per_step": statistics.mean(r["s_per_step"] for r in rows), "max_reserved_gb": mem}
out = {k: rate(k) for k in ["prof-cka-solo", "prof-cka-pair-a", "prof-cka-pair-b", "prof-sft-solo",
                            "prof-sft-pair-a", "prof-sft-pair-b", "prof-cka-m32"]}
for m in ("cka", "sft"):
    solo, a, b = out[f"prof-{m}-solo"], out[f"prof-{m}-pair-a"], out[f"prof-{m}-pair-b"]
    if solo and a and b:
        out[f"{m}_pair_gain"] = (a["tokens_per_s"] + b["tokens_per_s"]) / solo["tokens_per_s"]
if out["prof-cka-m32"] and out["prof-cka-solo"]:
    out["cka_micro32_gain"] = out["prof-cka-m32"]["tokens_per_s"] / out["prof-cka-solo"]["tokens_per_s"]
pathlib.Path("results/packing.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
PY
rm -rf checkpoints/prof-*
