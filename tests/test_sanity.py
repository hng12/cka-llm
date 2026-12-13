"""The experimental plan's ten sanity checks (listed in results/experiments/main/PROCEDURE.md,
section 5), on a tiny random OLMo 2 (CPU, fp32),
plus the trainer features the experiment relies on (snapshots, dev/test
evaluation, gradient-norm diagnostics, automatic evaluation, time-limit exit).

The real-model (GPU, bf16) counterparts of checks 1, 4 and 8 are
scripts/check_determinism.py -> results/checks/determinism.json.
"""

import json
import os
import stat
import types

import pytest
import torch

from ckallm.config import load_config
from ckallm.losses import LOSSES, build_losses, linear_cka, masked_linear_cka
from ckallm.losses.base import token_mask
from ckallm.paths import ROOT
from ckallm.training import Trainer
from ckallm.training.gradients import GradAccumulator, subset_params
from ckallm.training.trainer import HoldExit, TimeLimitExit
from tests.conftest import train_config

CE = {"type": "ce"}
CKA = {"type": "cka", "weight": 0.5}


def rows(run_dir):
    return [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]


def steps(trainer, n):
    trainer.run_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for _ in range(n):
        values, info = trainer.train_step()
        trainer.step += 1
        out.append(values)
    return out


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


# 1 ---------------------------------------------------------------------------------
def test_lambda_zero_reproduces_sft(chat_data, tmp_path):
    sft = Trainer(train_config(chat_data), tmp_path / "sft")
    cka0 = Trainer(train_config(chat_data, losses=[CE, {**CKA, "weight": 0.0}]), tmp_path / "cka0")
    a, b = steps(sft, 3), steps(cka0, 3)
    assert [r["ce"] for r in a] == [r["ce"] for r in b]          # bit for bit
    assert torch.equal(flat(sft.model), flat(cka0.model))


# 2 ---------------------------------------------------------------------------------
@pytest.mark.parametrize("loss", [CKA, {"type": "cka", "weight": 0.5, "layers": "mid"},
                                  {"type": "mse", "weight": 0.5, "normalize": "teacher_rms"}])
def test_frozen_teacher_is_never_updated(chat_data, tmp_path, loss):
    t = Trainer(train_config(chat_data, losses=[CE, loss]), tmp_path / "run")
    before = flat(t.teacher.model).clone()
    steps(t, 3)
    assert all(not p.requires_grad and p.grad is None for p in t.teacher.model.parameters())
    assert torch.equal(flat(t.teacher.model), before)
    assert not torch.equal(flat(t.model), before)                 # while the student moved


# 3 ---------------------------------------------------------------------------------
def test_ema_teacher_starts_at_base_and_moves_only_by_ema(chat_data, tmp_path):
    decay = 0.9
    t = Trainer(train_config(chat_data, losses=[CE, CKA], teacher={"type": "ema", "decay": decay}), tmp_path / "r")
    assert torch.equal(flat(t.teacher.model), flat(t.model))       # starts at the base weights
    teacher0 = flat(t.teacher.model).clone()
    steps(t, 1)
    student1 = flat(t.model)
    assert torch.allclose(flat(t.teacher.model), decay * teacher0 + (1 - decay) * student1, atol=1e-6)
    assert all(not p.requires_grad and p.grad is None for p in t.teacher.model.parameters())


# 4 ---------------------------------------------------------------------------------
@pytest.mark.parametrize("loss", [CKA, {"type": "cka", "layers": "mid"}, {"type": "mse", "normalize": "teacher_rms"}])
def test_anchor_and_its_gradient_are_zero_at_identical_init(chat_data, tmp_path, loss):
    t = Trainer(train_config(chat_data, losses=[CE, loss], diagnostics={"drift": False, "grad_norms_every": 1}),
                tmp_path / "run")
    values, info = t.train_step(grad_norms=True)
    name = loss["type"]
    assert values[name] == pytest.approx(0.0, abs=1e-7)
    assert info["grad"][f"grad/{name}"] == pytest.approx(0.0, abs=1e-6)
    assert info["grad"]["grad/ce"] > 1e-3


# 5 ---------------------------------------------------------------------------------
def test_cka_mid_anchors_the_middle_third():
    def layers(config):
        reg = [s for s in load_config(ROOT / config)["losses"] if s["type"] != "ce"]
        return build_losses(reg, num_layers=16)[0].layers
    assert layers("configs/train/cka_mid.yaml") == [6, 7, 8, 9, 10]          # blocks 6-10 of 16
    assert layers("configs/train/cka.yaml") == list(range(1, 17))           # every block output
    assert layers("configs/train/mse.yaml") == list(range(1, 17))


# 6 ---------------------------------------------------------------------------------
def test_methods_compare_the_same_tokens_and_batches(chat_data, tmp_path):
    specs = {c: [s for s in load_config(ROOT / f"configs/train/{c}.yaml")["losses"] if s["type"] != "ce"][0]
             for c in ("cka", "cka_mid", "mse")}
    assert {s.get("positions", "all") for s in specs.values()} == {"all"}   # every non-pad token
    assert {s.get("granularity", "sequence") for s in specs.values() if s["type"] == "cka"} == {"sequence"}
    batches = {}
    for name, losses in (("sft", [CE]), ("cka", [CE, CKA]), ("mse", [CE, {"type": "mse", "weight": 0.5}])):
        t = Trainer(train_config(chat_data, losses=losses), tmp_path / name)
        batches[name] = [next(t.streams["train"])["input_ids"] for _ in range(4)]
    for name in ("cka", "mse"):
        assert all(torch.equal(a, b) for a, b in zip(batches["sft"], batches[name]))


# 7 ---------------------------------------------------------------------------------
def test_padding_is_excluded():
    torch.manual_seed(0)
    x, y = torch.randn(1, 10, 16), torch.randn(1, 10, 16) + 0.5 * torch.randn(1, 10, 16)
    padded_x = torch.cat([x, 1e3 * torch.randn(1, 6, 16)], 1)      # garbage in padded positions
    padded_y = torch.cat([y, -1e3 * torch.randn(1, 6, 16)], 1)
    mask = torch.tensor([[True] * 10 + [False] * 6])
    assert float(masked_linear_cka(padded_x, padded_y, mask)[0]) == pytest.approx(float(linear_cka(x[0], y[0])), abs=1e-6)
    batch = {"input_ids": torch.zeros(1, 16, dtype=torch.long), "labels": torch.full((1, 16), -100),
             "attention_mask": mask.long()}
    head = torch.nn.Linear(16, 4)
    out = lambda hs: types.SimpleNamespace(hidden_states=hs, last_hidden=hs[-1], head=head)   # noqa: E731
    for spec in ({"type": "cka"}, {"type": "mse"}, {"type": "mse", "normalize": "teacher_rms"}):
        loss = LOSSES.build(spec, num_layers=1)
        a = loss(batch, out((padded_x, padded_x)), out((padded_y, padded_y)))
        unpadded = {k: v[:, :10] for k, v in batch.items()}
        b = loss(unpadded, out((x, x)), out((y, y)))
        assert float(a) == pytest.approx(float(b), rel=1e-5), spec
        assert loss.count(batch) == loss.count(unpadded)


# 8 ---------------------------------------------------------------------------------
def _cka64(x, y):
    x, y = x.double() - x.double().mean(0), y.double() - y.double().mean(0)
    kx, ky = x @ x.T, y @ y.T
    return float((kx * ky).sum() / (kx.norm() * ky.norm()))


@pytest.mark.parametrize("n,d", [(64, 128), (512, 32)])            # Gram and feature forms
def test_cka_is_numerically_stable(n, d):
    torch.manual_seed(0)
    x = torch.randn(n, d)
    x[:, 0] *= 1e4                                                   # massive-activation outlier dimension
    y = x + 1e-2 * torch.randn(n, d) * x.std(0)
    assert 1 - float(linear_cka(x, y)) == pytest.approx(1 - _cka64(x, y), abs=2e-6)
    iso = torch.randn(n, d)                                          # flat spectrum: smallest Gram norms
    assert float(linear_cka(iso, iso)) == pytest.approx(1.0, abs=1e-6)     # no eps bias at identity
    assert float(linear_cka((x * 1e3).bfloat16(), (y * 1e3).bfloat16())) == pytest.approx(
        _cka64((x * 1e3).bfloat16().float(), (y * 1e3).bfloat16().float()), abs=1e-5)
    z = x.clone().requires_grad_(True)
    (1 - linear_cka(z, x)).backward()                               # at the optimum
    assert torch.isfinite(z.grad).all() and float(z.grad.abs().max()) < 1e-5


def test_cka_ignores_bf16_autocast():
    """Under bf16 autocast the Gram products would round to bf16 (1 - CKA(x, x) ~ 1e-4)."""
    torch.manual_seed(0)
    x = torch.randn(2, 40, 64)
    y = x + 0.05 * torch.randn_like(x)
    mask = torch.ones(2, 40, dtype=torch.bool)
    ref = masked_linear_cka(x, y, mask)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        same = masked_linear_cka(x, x, mask)
        near = masked_linear_cka(x, y, mask)
        single = linear_cka(x[0], y[0])
    assert same.dtype == torch.float32 and torch.allclose(same, torch.ones(2), atol=1e-6)
    assert torch.allclose(near, ref, atol=1e-6) and float(single) == pytest.approx(float(ref[0]), abs=1e-6)


# 9 ---------------------------------------------------------------------------------
def test_loss_scale_does_not_depend_on_the_number_of_layers():
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 4)
    base = torch.randn(2, 12, 8)
    student = types.SimpleNamespace(hidden_states=tuple(base + 0.3 * torch.randn_like(base) for _ in range(4)),
                                    head=head)
    student.last_hidden = student.hidden_states[-1]
    teacher = types.SimpleNamespace(hidden_states=(base,) * 4, head=head, last_hidden=base)
    batch = {"input_ids": torch.zeros(2, 12, dtype=torch.long), "labels": torch.full((2, 12), -100),
             "attention_mask": torch.ones(2, 12, dtype=torch.long)}
    for spec in ({"type": "cka"}, {"type": "mse", "normalize": "teacher_rms"}):
        per_layer = [float(LOSSES.build({**spec, "layers": [k]}, num_layers=3)(batch, student, teacher))
                     for k in (1, 2, 3)]
        loss = LOSSES.build({**spec, "layers": [1, 2, 3]}, num_layers=3)
        assert float(loss(batch, student, teacher)) == pytest.approx(sum(per_layer) / 3, rel=1e-5)
        assert loss.layer_sums.tolist() == pytest.approx(per_layer, rel=1e-5)


# 10 --------------------------------------------------------------------------------
def test_time_limit_exit_and_resume_restore_everything(chat_data, tmp_path):
    cfg = train_config(chat_data, losses=[CE, {**CKA, "max_tokens": 16}], train={"max_steps": 5},
                       teacher={"type": "ema", "decay": 0.8}, weighting={"type": "ema_ratio"})
    a = Trainer(cfg, tmp_path / "a")
    a.fit()

    b = Trainer(cfg, tmp_path / "b")
    original = b.train_step
    def step_then_signal(*args, **kw):                              # SIGUSR1 arrives during step 2
        out = original(*args, **kw)
        if b.step == 1:
            b._stop = "SIGUSR1"
        return out
    b.train_step = step_then_signal
    with pytest.raises(TimeLimitExit):
        b.fit()
    assert sorted(p.name for p in (tmp_path / "b" / "checkpoints").iterdir()) == ["step_0000002"]
    b2 = Trainer(cfg, tmp_path / "b")
    b2.fit()

    ra = {r["step"]: r for r in rows(tmp_path / "a") if "train/ce" in r}
    rb = {r["step"]: r for r in rows(tmp_path / "b") if "train/ce" in r}
    for step in (3, 4, 5):
        for key in ("train/ce", "train/cka", "weight/cka", "lr", "examples_seen"):
            assert rb[step][key] == pytest.approx(ra[step][key], rel=1e-5), (step, key)
    assert torch.allclose(flat(a.teacher.model), flat(b2.teacher.model), atol=1e-6)   # EMA state
    assert torch.allclose(flat(a.model), flat(b2.model), atol=1e-6)


# --- features the experiment relies on ---------------------------------------------
def test_snapshots_dev_test_halves_and_eval_only_streams(chat_data, text_data, tmp_path):
    cfg = train_config(chat_data, losses=[CE, CKA], train={"max_steps": 6, "epochs": 1},
                       eval={"every": 0, "max_batches": None, "data": {"text": text_data}},
                       checkpoint={"every": 0, "keep": 1, "snapshot_every_epochs": 0.25})
    t = Trainer(cfg, tmp_path / "run")
    assert t.steps_per_epoch == 7 and t.snapshot_steps == [2, 4, 5]    # 58 rows // 8; round(k x 1.75) < 6
    t.fit()
    for step in (2, 4):
        snap = tmp_path / "run" / "snapshots" / f"step_{step:07d}"
        meta = json.loads((snap / "ckallm_run.json").read_text())
        assert meta["steps"] == step and (snap / "model.safetensors").exists()
        tok = json.loads((snap / "tokenizer_config.json").read_text())
        assert tok["tokenizer_class"] == "GPT2Tokenizer" and "<|assistant|>" in tok["chat_template"]
        conf = json.loads((snap / "config.json").read_text())   # transformers 4.x (OLMES) keys
        assert conf["rope_theta"] == conf["rope_parameters"]["rope_theta"] and conf["torch_dtype"] == "bfloat16"
    evals = [r for r in rows(tmp_path / "run") if "val/train/ce" in r]
    assert [r["step"] for r in evals] == [0, 2, 4, 5, 6]               # 0: the starting model
    last = evals[-1]
    for key in ("dev/train/ce", "test/train/ce", "dev/train/cka", "val/text/ce", "dev/text/ce", "test/text/ce"):
        assert key in last
    lo, hi = sorted((last["dev/train/ce"], last["test/train/ce"]))
    assert lo <= last["val/train/ce"] <= hi                           # pooled = token-weighted mix


def test_gradient_norm_diagnostics_match_a_direct_computation(chat_data, tmp_path):
    t = Trainer(train_config(chat_data, losses=[CE, CKA]), tmp_path / "run")
    steps(t, 2)                                                      # move away from the teacher
    state = {k: v.clone() for k, v in t.model.state_dict().items()}
    stream_state = t.streams["train"].state_dict()
    _, info = t.train_step(grad_norms=True)
    g = info["grad"]
    assert g["grad/ratio_ce_over_cka"] == pytest.approx(g["grad/ce"] / g["grad/cka"])
    assert g["grad_weighted/cka"] == pytest.approx(0.5 * g["grad/cka"])

    t.model.load_state_dict(state)                                   # the same step, by hand
    t.streams["train"].load_state_dict(stream_state)
    micro = [next(t.streams["train"]) for _ in range(t.accum)]
    params = [p for _, p in subset_params(t.model, "blocks")]
    acc = GradAccumulator(params, ["ce", "cka"])
    counts = {l.name: sum(l.count(mb) for mb in micro) for l in t.losses}
    from ckallm.models import forward
    for mb in micro:
        student, teacher = forward(t.model, mb, True), t.teacher(mb, True)
        for loss in t.losses:
            acc.add(loss.name, loss(mb, student, teacher) / counts[loss.name], retain_graph=True)
    norms = acc.norms()
    assert norms["ce"] == pytest.approx(g["grad/ce"], rel=1e-4)
    assert norms["cka"] == pytest.approx(g["grad/cka"], rel=1e-4)
    assert acc.cosine("ce", "cka") == pytest.approx(g["grad/cos_ce_cka"], abs=1e-3)


def test_auto_eval_submits_one_job_per_export(chat_data, tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "sbatch.log"
    fake = bindir / "sbatch"
    fake.write_text(f"#!/bin/sh\necho \"$@\" >> {log}\necho 4242\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    cfg = train_config(chat_data, train={"max_steps": 4, "epochs": 1}, run_name="unit",
                       checkpoint={"every": 0, "keep": 1, "snapshot_every_epochs": 0.25},
                       auto_eval={"jobs": ["--group retention --full"], "final_jobs": ["--group instruct"]})
    Trainer(cfg, tmp_path / "run").fit()
    calls = log.read_text().splitlines()
    assert calls == ["--parsable --job-name=olmes-unit@2 slurm/run_olmes.sbatch unit@2 --group retention --full",
                     "--parsable --job-name=olmes-unit slurm/run_olmes.sbatch unit --group retention --full",
                     "--parsable --job-name=olmes-unit slurm/run_olmes.sbatch unit --group instruct"]
    recorded = [json.loads(l) for l in (tmp_path / "run" / "evals.jsonl").read_text().splitlines()]
    assert [r["job"] for r in recorded] == ["4242"] * 3


def test_run_info_records_seeds_environment_and_data(chat_data, tmp_path):
    Trainer(train_config(chat_data, seed=3, data_seed=7), tmp_path / "run").fit()
    info = json.loads((tmp_path / "run" / "run_info.jsonl").read_text().splitlines()[0])
    assert info["seeds"] == {"python": 3, "numpy": 3, "torch": 3, "cuda": 3, "data_order": 7, "data_loader": 7}
    assert info["libraries"]["torch"] and info["libraries"]["python"]
    assert info["git"]["commit"] and "dirty" in info["git"]
    assert info["data"]["train"]["processed_dir"] and info["schedule"]["total_steps"] == 3
    assert info["determinism"]["algorithms"] is False


def test_hold_file_checkpoints_and_stops(chat_data, tmp_path, monkeypatch):
    hold = tmp_path / "HOLD"                     # never the real ROOT/HOLD: that would pause live jobs
    monkeypatch.setattr("ckallm.training.trainer.HOLD", hold)
    cfg = train_config(chat_data, train={"max_steps": 4})
    hold.write_text("")
    with pytest.raises(HoldExit):
        Trainer(cfg, tmp_path / "run").fit()
    assert [p.name for p in (tmp_path / "run" / "checkpoints").iterdir()] == ["step_0000001"]
    hold.unlink()
    Trainer(cfg, tmp_path / "run").fit()         # resumes and finishes
    assert (tmp_path / "run" / "final" / "ckallm_run.json").exists()
