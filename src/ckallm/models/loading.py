"""Load the pinned OLMo-2 base checkpoint as a trainable student or frozen teacher."""

from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from ckallm.paths import CONFIGS

BASE_MODEL_CONFIG = CONFIGS / "models" / "olmo2_1b_base.yaml"


def load_model_config(path: Path = BASE_MODEL_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_tokenizer(cfg: dict | None = None):
    cfg = cfg or load_model_config()
    return AutoTokenizer.from_pretrained(cfg["name"], revision=cfg["revision"])


def load_model(cfg: dict | None = None, *, frozen: bool = False, device: str | None = None):
    """Student (frozen=False) or teacher/reference (frozen=True) from the same weights."""
    cfg = cfg or load_model_config()
    model = AutoModelForCausalLM.from_pretrained(
        cfg["name"], revision=cfg["revision"], dtype=getattr(torch, cfg["dtype"])
    )
    if device is not None:
        model.to(device)
    if frozen:
        model.eval()
        model.requires_grad_(False)
    return model
