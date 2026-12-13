#!/bin/bash
# Exact-resume check on the real model with strict determinism (warn_only=false,
# so PyTorch's deterministic memory-efficient attention backward is used):
#   sbatch --job-name=check-resume slurm/gpu.sbatch bash scripts/jobs/check_resume.sh
# Two uninterrupted runs must match bit for bit; a run stopped by SIGUSR1 and
# resumed must match them too. Also times strict vs default kernels.
# -> results/checks/resume_check.json
if [ -f results/checks/resume_check.json ] && [ -z "$FORCE" ]; then echo "results/checks/resume_check.json exists (set FORCE=1 to redo)"; exit 0; fi
set -eo pipefail
strict=(loggers=[] train.max_steps=12 checkpoint.every=0 determinism.algorithms=true determinism.warn_only=false diagnostics.grad_norms_every=3)
fast=(loggers=[] train.max_steps=12 checkpoint.every=0)
for cfg in cka_ema cka; do
    python scripts/train.py configs/train/$cfg.yaml --smoke --set run_name=resume-$cfg-a "${strict[@]}"
    python scripts/train.py configs/train/$cfg.yaml --smoke --set run_name=resume-$cfg-b "${strict[@]}"
    python scripts/train.py configs/train/$cfg.yaml --smoke --set run_name=resume-$cfg-sig "${strict[@]}" &
    pid=$!
    until grep -q '"step": 5,' checkpoints/resume-$cfg-sig/metrics.jsonl 2>/dev/null; do sleep 1; done
    kill -USR1 $pid
    rc=0; wait $pid || rc=$?
    echo "$cfg: exit code after SIGUSR1: $rc"
    test "$rc" -eq 75
    python scripts/train.py configs/train/$cfg.yaml --smoke --set run_name=resume-$cfg-sig "${strict[@]}"
    python scripts/train.py configs/train/$cfg.yaml --smoke --set run_name=resume-$cfg-fast "${fast[@]}"
done
python - <<'PY'
import json, pathlib, statistics
from safetensors.torch import load_file
root = pathlib.Path("checkpoints")
def rows(run):
    return {r["step"]: r for r in map(json.loads, (root / run / "metrics.jsonl").read_text().splitlines()) if "train/ce" in r}
def weights_diff(a, b):
    wa, wb = load_file(root / a / "final" / "model.safetensors"), load_file(root / b / "final" / "model.safetensors")
    return max(float((wa[k].float() - wb[k].float()).abs().max()) for k in wa)
out = {}
for cfg in ["cka_ema", "cka"]:
    a, b, s, f = (rows(f"resume-{cfg}-{x}") for x in ("a", "b", "sig", "fast"))
    keys = ["train/ce", "train/cka", "grad_norm"]
    out[cfg] = {
        "repeat_max_abs_diff": {k: max(abs(a[t][k] - b[t][k]) for t in a) for k in keys},
        "resumed_max_abs_diff": {k: max(abs(a[t][k] - s[t][k]) for t in a) for k in keys},
        "final_weights_repeat": weights_diff(f"resume-{cfg}-a", f"resume-{cfg}-b"),
        "final_weights_resumed": weights_diff(f"resume-{cfg}-a", f"resume-{cfg}-sig"),
        "stopped": [r.get("event") for r in map(json.loads, (root / f"resume-{cfg}-sig" / "metrics.jsonl").read_text().splitlines()) if "event" in r],
        "s_per_step_strict": statistics.mean(r["s_per_step"] for t, r in a.items() if t > 2),
        "s_per_step_default": statistics.mean(r["s_per_step"] for t, r in f.items() if t > 2),
    }
pathlib.Path("results/checks/resume_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
PY
rm -rf checkpoints/resume-*
