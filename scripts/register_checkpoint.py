"""Add a finished training run to configs/models/registry.yaml for benchmarking.

    python scripts/register_checkpoint.py cka_seed0 --role ours
    sbatch slurm/run_olmes.sbatch cka_seed0                      # base-model suite (retention)
    sbatch slurm/run_olmes.sbatch cka_seed0 --group instruct     # post-trained suite (learning)
"""

import argparse
import json

import yaml

from ckallm.benchmarks.olmes import REGISTRY
from ckallm.paths import CHECKPOINTS, ROOT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_name")
    p.add_argument("--role", default="ours", choices=["ours", "baseline", "reproduction"])
    p.add_argument("--name", help="registry key (default: run_name)")
    args = p.parse_args()

    final = CHECKPOINTS / args.run_name / "final"
    if not (final / "config.json").exists():
        raise SystemExit(f"{final} has no saved model; has the run finished?")
    key = args.name or args.run_name
    registry = yaml.safe_load(REGISTRY.read_text())
    if key in registry:
        raise SystemExit(f"{key!r} is already in {REGISTRY}")
    run = json.loads((final / "ckallm_run.json").read_text())
    losses = ", ".join(l["type"] + (f"*{l['weight']}" if "weight" in l else "") for l in run["config"]["losses"])
    entry = {key: {"path": str(final.relative_to(ROOT)), "role": args.role,
                   "note": f"our run: losses [{losses}], {run['steps']} steps, commit {run['code_commit'][:8]}"}}
    with open(REGISTRY, "a") as f:
        f.write("\n" + yaml.safe_dump(entry, sort_keys=False))
    print(f"registered {key} -> {final}")


if __name__ == "__main__":
    main()
