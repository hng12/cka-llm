"""Training: the Trainer runs any combination of data streams, losses, weighting,
teacher and adapter described by a config (configs/train/_base.yaml)."""

from ckallm.training.loggers import LOGGERS, describe_run, run_group
from ckallm.training.trainer import Trainer

__all__ = ["LOGGERS", "Trainer", "describe_run", "run_group"]
