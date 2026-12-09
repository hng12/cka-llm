"""End-to-end trainer runs on a tiny random OLMo 2 (CPU): every method config
trains, exports an OLMES-ready checkpoint, and resumes exactly."""

import json
import math

import pytest

from ckallm.config import deep_merge
from ckallm.training import Trainer
from ckallm.training.trainer import HoldExit
from tests.conftest import train_config

CE = {"type": "ce"}
LORA = {"type": "lora", "r": 4, "alpha": 8}
METHODS = {
    "sft": {},
    "kl": {"losses": [CE, {"type": "kl", "weight": 0.5}]},
    "mse": {"losses": [CE, {"type": "mse", "weight": 0.5, "normalize": "teacher_rms"}]},
    "cosine": {"losses": [CE, {"type": "cosine", "weight": 0.5}]},
    "cka": {"losses": [CE, {"type": "cka", "weight": 0.5}]},
    "cka_mid_batch": {"losses": [CE, {"type": "cka", "layers": "mid", "granularity": "batch", "max_tokens": 64}]},
    "cka_dynamic": {"losses": [CE, {"type": "cka", "weight": 0.5}], "weighting": {"type": "ema_ratio"}},
    "cka_ema": {"losses": [CE, {"type": "cka", "weight": 0.5}], "teacher": {"type": "ema", "decay": 0.9}},
    "lora": {"model": {"adapter": LORA}},
    "lora_cka": {"model": {"adapter": LORA}, "teacher": {"type": "adapter_disabled"},
                 "losses": [CE, {"type": "cka", "weight": 0.5}]},
}


def rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("method", METHODS)
def test_method_trains_and_exports(method, chat_data, tmp_path):
    cfg = train_config(chat_data, **METHODS[method])
    final = Trainer(cfg, tmp_path / "run").fit()
    log = rows(tmp_path / "run")
    train = [r for r in log if "train/ce" in r]
    assert [r["step"] for r in train] == [1, 2, 3]
    assert all(math.isfinite(v) for r in log for k, v in r.items() if k.startswith(("train/", "val/", "drift/")))
    # Step 1 is computed before any update, so every anchor equals its teacher.
    for name in (k for k in train[0] if k.startswith("train/") and k not in ("train/ce", "train/total")):
        assert train[0][name] == pytest.approx(0.0, abs=1e-4), name
    assert log[-1]["drift/cka_mean"] <= 1.0001
    assert (final / "config.json").exists() and (final / "ckallm_run.json").exists()
    tok_cfg = json.loads((final / "tokenizer_config.json").read_text())
    assert "<|assistant|>" in (tok_cfg.get("chat_template") or (final / "chat_template.jinja").read_text())
    if "lora" in method:
        assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()


def test_second_data_stream(chat_data, text_data, tmp_path):
    cfg = train_config(chat_data, data={"anchor": text_data},
                       losses=[CE, {"type": "cka", "weight": 0.5, "stream": "anchor"}])
    Trainer(cfg, tmp_path / "run").fit()
    log = rows(tmp_path / "run")
    assert "train/cka" in next(r for r in log if "train/ce" in r) and "val/anchor/cka" in log[-1]


def test_resume_matches_uninterrupted(chat_data, tmp_path):
    cfg = train_config(chat_data, losses=[CE, {"type": "cka", "weight": 0.5, "max_tokens": 16}],
                       train={"max_steps": 4}, weighting={"type": "ema_ratio"})
    Trainer(cfg, tmp_path / "a").fit()

    interrupted = Trainer(cfg, tmp_path / "b")        # stop after 2 steps, checkpoint, restart
    (tmp_path / "b").mkdir()
    for _ in range(2):
        interrupted.train_step()
        interrupted.step += 1
    interrupted.save_checkpoint()
    Trainer(cfg, tmp_path / "b").fit()

    a = {r["step"]: r for r in rows(tmp_path / "a") if "train/ce" in r}
    b = {r["step"]: r for r in rows(tmp_path / "b") if "train/ce" in r}
    for step in (3, 4):
        for key in ("train/ce", "train/cka", "weight/cka"):
            assert b[step][key] == pytest.approx(a[step][key], rel=1e-5), (step, key)


def test_paused_run_is_an_exact_prefix(chat_data, tmp_path):
    cfg = train_config(chat_data, losses=[CE, {"type": "cka", "weight": 0.5, "max_tokens": 16}],
                       train={"max_steps": 4})
    Trainer(cfg, tmp_path / "a").fit()

    run = tmp_path / "b"
    run.mkdir()
    (run / "PAUSE_AT").write_text("2\n")
    with pytest.raises(HoldExit):
        Trainer(cfg, run).fit()
    with pytest.raises(HoldExit):                          # restarted while paused: no step is taken
        Trainer(cfg, run).fit()
    assert max(r["step"] for r in rows(run) if "train/ce" in r) == 2
    assert any("paused" in r.get("event", "") for r in rows(run))
    (run / "PAUSE_AT").unlink()                            # continue
    Trainer(cfg, run).fit()

    a = {r["step"]: r for r in rows(tmp_path / "a") if "train/ce" in r}
    b = {r["step"]: r for r in rows(run) if "train/ce" in r}
    for step in (3, 4):
        for key in ("train/ce", "train/cka"):
            assert b[step][key] == pytest.approx(a[step][key], rel=1e-5), (step, key)


def test_sft_learns(chat_data, tmp_path):
    cfg = train_config(chat_data, train={"max_steps": 25}, optim={"lr": 3e-3}, schedule={"warmup_ratio": 0.0},
                       diagnostics={"drift": False})
    Trainer(cfg, tmp_path / "run").fit()
    ce = [r["train/ce"] for r in rows(tmp_path / "run") if "train/ce" in r]
    assert ce[-1] < ce[0] - 2.0          # nats; a random init starts near ln(vocab) ~ 11.5


def test_config_inheritance_and_overrides(tmp_path):
    from ckallm.config import load_config
    from ckallm.paths import ROOT
    cfg = load_config(ROOT / "configs/train/cka_dynamic.yaml", ["losses.1.weight=0.3", "seed=2"])
    assert cfg["weighting"]["type"] == "ema_ratio" and cfg["teacher"]["type"] == "frozen"
    assert cfg["losses"][1] == {"type": "cka", "weight": 0.3, "layers": "all", "positions": "all",
                                "granularity": "sequence"}
    assert cfg["seed"] == 2 and cfg["batch"]["global_size"] == 128
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_finished_run_cleans_up_and_is_not_retrained(chat_data, tmp_path):
    cfg = train_config(chat_data, checkpoint={"every": 2, "keep": 1})
    final = Trainer(cfg, tmp_path / "run").fit()
    assert not (tmp_path / "run" / "checkpoints").exists()     # resumable state deleted after export
    logged = len(rows(tmp_path / "run"))
    assert Trainer(cfg, tmp_path / "run").fit() == final       # resubmitting a finished run is a no-op
    assert len(rows(tmp_path / "run")) == logged
