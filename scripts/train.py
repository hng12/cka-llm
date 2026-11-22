"""Train a model from a config.

    python scripts/train.py configs/train/cka.yaml
    python scripts/train.py configs/train/cka.yaml --set seed=1 losses.1.weight=0.3
    python scripts/train.py configs/train/cka.yaml --smoke          # 6-step pipeline check

Writes checkpoints/<run_name>/ (config.yaml, run_info.jsonl, metrics.jsonl,
checkpoints/, snapshots/, final/). Rerunning the same command resumes from the
latest checkpoint. Exits with code 75 when it checkpointed and stopped before a
Slurm time limit (slurm/train.sbatch then resubmits itself), and with 76 when it
checkpointed and stopped because the file HOLD exists in the repository root
(no resubmission; delete HOLD and resubmit to continue).
"""

import argparse
import sys
from pathlib import Path

from ckallm.config import load_config
from ckallm.paths import CHECKPOINTS
from ckallm.training import Trainer, describe_run
from ckallm.training.trainer import EXIT_HELD, EXIT_RESUBMIT, HOLD, HoldExit, TimeLimitExit

# --smoke: any config, shrunk to 6 steps on the 2k-conversation slice, with
# evaluation, snapshots, checkpointing and resume all exercised.
SMOKE = ["data.train=configs/data/tulu3_sft_smoke.yaml", "batch.global_size=16", "batch.micro_size=4",
         "train.max_steps=6", "train.epochs=1", "log.every=1", "eval.every=3", "eval.max_batches=4",
         "checkpoint.every=3", "auto_eval=null"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config", help="training config (configs/train/*.yaml)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--smoke", action="store_true", help="6-step pipeline check on a small data slice")
    args = p.parse_args()

    if HOLD.exists() and not args.smoke:
        print(f"{HOLD} exists: not starting (delete it and resubmit to continue)", flush=True)
        sys.exit(EXIT_HELD)
    cfg = load_config(args.config, (SMOKE if args.smoke else []) + args.set)
    suffix = "_smoke" if args.smoke else ""
    cfg["run_name"] = cfg.get("run_name") or f"{Path(args.config).stem}_seed{cfg['seed']}{suffix}"
    print(f"run {cfg['run_name']}: {describe_run(cfg)}", flush=True)
    try:
        Trainer(cfg, CHECKPOINTS / cfg["run_name"]).fit()
    except TimeLimitExit:
        sys.exit(EXIT_RESUBMIT)
    except HoldExit:
        sys.exit(EXIT_HELD)


if __name__ == "__main__":
    main()
