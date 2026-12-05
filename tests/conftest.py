"""Shared fixtures: the real OLMo 2 tokenizer, a tiny random OLMo 2, synthetic data."""

import json
import random

import pytest

from ckallm.config import deep_merge, load_config
from ckallm.models import load_tokenizer_from_spec
from ckallm.paths import ROOT

TOKENIZER_SPEC = "configs/models/olmo2_1b_base.yaml"
# Same architecture family as OLMo 2 1B, ~13M parameters (mostly the 100k vocab).
TINY_MODEL = {
    "config": {"model_type": "olmo2", "vocab_size": 100352, "hidden_size": 64, "intermediate_size": 128,
               "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 4,
               "max_position_embeddings": 512, "pad_token_id": 100277, "bos_token_id": 100257,
               "eos_token_id": 100257},
    "tokenizer": TOKENIZER_SPEC,
}
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho".split()


@pytest.fixture(scope="session")
def tokenizer():
    return load_tokenizer_from_spec(TOKENIZER_SPEC)


def _sentence(rng, lo=4, hi=25):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


def _local_cache(tmp_path, monkeypatch):
    """Keep this test's data and the datasets library's cache of its temporary files in tmp_path:
    in the project's .hf_cache they were never reused (~17 files per test) and 526 of them helped
    fill the shared file quota (2026-12-05)."""
    monkeypatch.setattr("ckallm.data.pipeline.DATA", tmp_path / "data")
    monkeypatch.setattr("datasets.config.HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.fixture
def chat_data(tmp_path, monkeypatch):
    """Data config for 64 synthetic conversations (some multi-turn, some with a system turn)."""
    _local_cache(tmp_path, monkeypatch)
    rng = random.Random(0)
    path = tmp_path / "chat.jsonl"
    with open(path, "w") as f:
        for i in range(64):
            msgs = [{"role": "user", "content": _sentence(rng)}, {"role": "assistant", "content": _sentence(rng)}]
            if i % 3 == 0:
                msgs = ([{"role": "system", "content": "Answer briefly."}] + msgs +
                        [{"role": "user", "content": _sentence(rng)}, {"role": "assistant", "content": _sentence(rng)}])
            f.write(json.dumps({"id": i, "messages": msgs}) + "\n")
    return {"name": "test_chat", "source": {"type": "files", "data_files": str(path)},
            "format": {"type": "chat", "chat_template": "configs/chat_templates/tulu.jinja"},
            "max_length": 256, "val_examples": 8}


@pytest.fixture
def text_data(tmp_path, monkeypatch):
    """Data config for synthetic plain-text documents (the `anchor` stream)."""
    _local_cache(tmp_path, monkeypatch)
    rng = random.Random(1)
    path = tmp_path / "text.jsonl"
    with open(path, "w") as f:
        for i in range(48):
            f.write(json.dumps({"text": " ".join(_sentence(rng) for _ in range(6))}) + "\n")
    return {"name": "test_text", "source": {"type": "files", "data_files": str(path)},
            "format": {"type": "text", "chunk": True, "min_length": 8}, "max_length": 64, "val_examples": 4}


def train_config(train_data: dict, **overrides) -> dict:
    """configs/train/_base.yaml shrunk to a tiny CPU run, plus overrides."""
    cfg = load_config(ROOT / "configs/train/_base.yaml")
    cfg = deep_merge(cfg, {
        "data": {"train": train_data}, "precision": "fp32", "build_data": True,
        "model": {"init": TINY_MODEL, "gradient_checkpointing": True},
        "batch": {"global_size": 8, "micro_size": 4, "group_by_length": 1},
        "train": {"epochs": 1, "max_steps": 3},
        "optim": {"lr": 1e-3},
        "log": {"every": 1}, "eval": {"every": 0, "max_batches": 2, "data": {}},
        "checkpoint": {"every": 0, "keep": 1}, "diagnostics": {"drift": True},
        "loggers": [], "run_name": "test",
    })
    cfg["eval"]["data"] = {}     # no evaluation-only streams (the base config's C4) unless a test adds them
    return deep_merge(cfg, overrides)
