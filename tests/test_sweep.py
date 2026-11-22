"""Sweep expansion: names, calibrated weights, and the controlled-variables check."""

import pytest

from ckallm import sweeps as sweep
from ckallm.training import describe_run

SPEC = {
    "name": "t",
    "common": {"data.train": "configs/data/tulu3_sft_100k.yaml", "eval.max_batches": None},
    "seeds": [0, 1],
    "relative_weights": [0.1, 1],
    "methods": {
        "sft": {"config": "configs/train/sft.yaml"},
        "mse": {"config": "configs/train/mse.yaml", "weight_key": "losses.1.weight", "unit_weight": 1.3},
        "cka_mid": {"config": "configs/train/cka_mid.yaml", "weight_key": "losses.1.weight", "unit_weight": 5.0},
    },
}


def test_expand_names_weights_and_overrides():
    runs = sweep.expand(SPEC)
    assert [r["name"] for r in runs if r["seed"] == 0] == ["t-sft-s0", "t-mse-c0.1-s0", "t-mse-c1-s0",
                                                         "t-cka_mid-c0.1-s0", "t-cka_mid-c1-s0"]
    by_name = {r["name"]: r["cfg"] for r in runs}
    assert by_name["t-mse-c0.1-s0"]["losses"][1]["weight"] == pytest.approx(0.13)
    cka = by_name["t-cka_mid-c1-s1"]["losses"][1]
    assert (cka["type"], cka["weight"], cka["layers"]) == ("cka", 5.0, "mid")
    cfg = by_name["t-sft-s1"]
    assert (cfg["seed"], cfg["run_name"], cfg["data"]["train"], cfg["eval"]["max_batches"]) == \
        (1, "t-sft-s1", "configs/data/tulu3_sft_100k.yaml", None)
    assert "MSE(0.13, all, rel)" in describe_run(by_name["t-mse-c0.1-s0"])
    assert [r["name"] for r in sweep.expand(SPEC, seeds=[2], only=["sft", "mse:1"])] == ["t-sft-s2", "t-mse-c1-s2"]


def test_controlled_check():
    sweep.check_controlled(sweep.expand(SPEC))
    lora = {**SPEC, "methods": {**SPEC["methods"], "lora": {"config": "configs/train/lora.yaml"}}}
    with pytest.raises(SystemExit, match="optim"):            # LoRA's own learning rate
        sweep.check_controlled(sweep.expand(lora))
    sweep.check_controlled(sweep.expand(lora), allowed=["optim.lr"])
