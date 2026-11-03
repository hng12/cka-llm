"""Run names describe each setup; wandb logging works end to end (offline mode)."""

import json

import pytest

from ckallm.config import load_config
from ckallm.paths import ROOT
from ckallm.training import Trainer, describe_run, run_group
from tests.conftest import train_config

DATA = "tulu3_sft | lr 2e-05, 1 ep | seed 0"
EXPECTED = {
    "sft": f"SFT | {DATA}",
    "kl": f"SFT+KL(0.1) | {DATA}",
    "mse": f"SFT+MSE(0.1, all, rel) | {DATA}",
    "cosine": f"SFT+Cos(0.1, all) | {DATA}",
    "cka": f"SFT+CKA(0.1, all) | {DATA}",
    "cka_mid": f"SFT+CKA(0.1, mid) | {DATA}",
    "cka_dynamic": f"SFT+CKA(0.1, all) [ema_ratio] | {DATA}",
    "cka_ema": f"SFT+CKA(0.1, all) teacher=EMA(0.999) | {DATA}",
    "lora": "LoRA-r16 SFT | tulu3_sft | lr 0.0002, 1 ep | seed 0",
    "lora_cka": "LoRA-r16 SFT+CKA(0.1, all) | tulu3_sft | lr 0.0002, 1 ep | seed 0",
}


@pytest.mark.parametrize("method", EXPECTED)
def test_run_names_describe_each_method_config(method):
    cfg = load_config(ROOT / f"configs/train/{method}.yaml")
    assert describe_run(cfg) == EXPECTED[method]


def test_names_show_subset_seed_and_group():
    cfg = load_config(ROOT / "configs/train/cka.yaml",
                      ["seed=2", "data.train={name: tulu3_sft, select: {num_examples: 100000}}"])
    assert describe_run(cfg) == "SFT+CKA(0.1, all) | tulu3_sft 100k | lr 2e-05, 1 ep | seed 2"
    assert run_group(cfg) == "SFT+CKA(0.1, all) | tulu3_sft 100k | lr 2e-05, 1 ep"


def test_wandb_offline_logging(chat_data, tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")          # never touches the network
    monkeypatch.setenv("WANDB_SILENT", "true")
    cfg = train_config(chat_data, loggers=[{"type": "wandb", "project": "cka-test"}])
    Trainer(cfg, tmp_path / "run").fit()
    run_id = (tmp_path / "run" / "wandb_run_id").read_text().strip()
    offline = list((tmp_path / "run" / "wandb").glob(f"offline-run-*-{run_id}"))
    assert len(offline) == 1 and any(offline[0].glob("*.wandb"))
    Trainer(cfg, tmp_path / "run").fit()                  # a resumed run keeps the same wandb id
    assert (tmp_path / "run" / "wandb_run_id").read_text().strip() == run_id
