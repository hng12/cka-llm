"""Training loop: pluggable data streams, losses, weighting, teachers and adapters.

Everything is driven by one config dict; configs/train/_base.yaml documents
every key. One optimizer step:
  1. draw `accum` micro-batches from each data stream the losses use;
  2. count every loss's units over the whole step (its normaliser);
  3. per micro-batch: student forward (+ teacher forward if needed), each loss
     = sum / step-count, weighted, backward;
  4. clip, step, schedule; update the teacher (e.g. EMA) and the weighting.
Validation (separate development and test halves), representation-drift
diagnostics, per-loss gradient norms, resumable checkpoints, HF-format
snapshots for benchmark evaluation (submitted automatically), and the final
export (Hugging Face format + chat template, ready for OLMES) follow.

Runs stop cleanly before a Slurm time limit: on SIGUSR1 or SIGTERM the trainer
finishes the current step, saves a resumable checkpoint and raises
TimeLimitExit (scripts/train.py then exits with code 75 and slurm/train.sbatch
resubmits the same command, which resumes). A run whose directory holds PAUSE_AT
(a step number) checkpoints at that step and stops the same way as under HOLD;
scripts/experiment.py pause / continue write and remove it.
"""

import contextlib
import copy
import datetime
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import get_scheduler

from ckallm.config import fingerprint, resolve_ref
from ckallm.data import MicroBatchStream, PadCollator, load_dataset
from ckallm.data.formats import IGNORE
from ckallm.losses import WEIGHTINGS, build_losses, masked_linear_cka
from ckallm.models import (ADAPTERS, TEACHERS, describe_spec, forward, load_model_from_spec,
                           load_tokenizer_from_spec, make_config_portable, save_tokenizer)
from ckallm.models.teachers import AdapterDisabledTeacher, EMATeacher, FrozenTeacher
from ckallm.paths import ROOT
from ckallm.training.gradients import subset_params
from ckallm.training.loggers import build_loggers
from ckallm.training.repro import configure_determinism, environment, seed_everything

EXIT_RESUBMIT = 75   # "checkpointed before the time limit; resubmit to continue"
EXIT_HELD = 76       # "checkpointed because ROOT/HOLD exists; do not resubmit"
HOLD = ROOT / "HOLD"  # create to pause every run (they checkpoint and stop); delete + resubmit to resume
PAUSE_FILE = "PAUSE_AT"  # <run dir>/PAUSE_AT = a step: this run checkpoints there and stops (exit EXIT_HELD)


class TimeLimitExit(Exception):
    """Raised after the trainer checkpointed because the job is about to end."""


class HoldExit(Exception):
    """Raised after the trainer checkpointed because the HOLD file exists or the run reached PAUSE_AT."""


def git_commit() -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else "uncommitted"


def eval_halves(n: int) -> dict[str, list[int]]:
    """Fixed development / test halves of a validation split: even / odd rows.
    Development numbers are for choosing hyperparameters and checkpoints; test
    numbers only for reporting."""
    return {"dev": list(range(0, n, 2)), "test": list(range(1, n, 2))}


class Trainer:
    def __init__(self, cfg: dict, run_dir: Path):
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise NotImplementedError("multi-process training is not supported yet; OLMo 2 1B fits one GPU")
        self.cfg, self.run_dir = cfg, run_dir
        self.determinism = configure_determinism(cfg.get("determinism"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fraction = os.environ.get("CKALLM_GPU_MEMORY_FRACTION")   # set by slurm/train_pack.sbatch
        if fraction and self.device.type == "cuda":
            # Several runs share this GPU: cap this process's caching allocator so one run's
            # cached-but-free blocks never starve another (an execution detail, not a setting).
            torch.cuda.set_per_process_memory_fraction(float(fraction))
        self.amp_dtype = {"bf16": torch.bfloat16, "fp32": None}[cfg["precision"]]
        # TF32 only affects float32 matmuls (under bf16 autocast: the CKA Gram products).
        torch.backends.cuda.matmul.allow_tf32 = cfg.get("tf32", True)
        # cuDNN attention builds a new plan for every new sequence length (~44 ms of
        # CPU per backward with dynamic padding), leaving the GPU idle; PyTorch then
        # uses its memory-efficient kernel, which supports padding masks.
        torch.backends.cuda.enable_cudnn_sdp(cfg["model"].get("cudnn_attention", False))
        self.seeds = seed_everything(cfg)

        mcfg = cfg["model"]
        self.tokenizer = load_tokenizer_from_spec(mcfg["init"])
        eval_only = (cfg.get("eval") or {}).get("data") or {}
        specs = {**{s: spec for s, spec in eval_only.items() if spec},
                 **{s: spec for s, spec in cfg["data"].items() if spec}}
        self.data = {}
        # "train" last, so its chat template is the one left on the tokenizer.
        for stream in sorted(specs, key=lambda s: s == "train"):
            self.data[stream] = load_dataset(resolve_ref(specs[stream], ROOT), self.tokenizer,
                                             build=cfg["build_data"])
        self.eval_only = sorted(set(specs) - {s for s, spec in cfg["data"].items() if spec})

        model = load_model_from_spec(mcfg["init"], mcfg["dtype"], mcfg["attn_implementation"])
        if mcfg["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if mcfg.get("adapter"):
            model = ADAPTERS.build(mcfg["adapter"], model=model)
        self.model = model.to(self.device).train()

        num_layers = self.model.config.num_hidden_layers
        self.losses = build_losses(cfg["losses"], num_layers=num_layers)
        missing = {loss.stream for loss in self.losses} - set(cfg["data"])
        if missing:
            raise ValueError(f"losses use data streams {sorted(missing)} that are not configured under data:")
        self.weighting = WEIGHTINGS.build(cfg["weighting"], losses=self.losses)
        # Eval-only streams (e.g. general text) are scored by next-token CE on every token.
        self.eval_ce = build_losses([{"type": "ce"}], num_layers=num_layers)[0]

        tcfg = cfg.get("teacher") or ({"type": "frozen"} if any(l.needs_teacher for l in self.losses) else None)
        if tcfg and tcfg["type"] == "frozen" and "dtype" not in tcfg:
            # The student's weight dtype, run under the same autocast: at step 0 student
            # and teacher compute identically, so every anchor and its gradient start at 0.
            tcfg = {**tcfg, "dtype": mcfg["dtype"]}
        self.teacher_cfg = tcfg
        self.teacher = TEACHERS.build(tcfg, student=self.model, student_spec=mcfg["init"], device=self.device,
                                      attn_implementation=mcfg["attn_implementation"]) if tcfg else None
        self.reference = self._drift_reference(tcfg) if cfg["diagnostics"]["drift"] else None

        b = cfg["batch"]
        if b["global_size"] % b["micro_size"]:
            raise ValueError("batch.global_size must be a multiple of batch.micro_size")
        self.micro, self.accum = b["micro_size"], b["global_size"] // b["micro_size"]
        self.collate = PadCollator(self.tokenizer.pad_token_id, multiple_of=b.get("pad_to_multiple_of", 8))
        data_seed = self.seeds["data_order"]
        # group_by_length "step": sort each optimizer step's examples by length before
        # splitting them into micro-batches. The step's examples (and so, with per-step
        # loss normalisation, its gradient) are unchanged; padding drops sharply.
        group = self.accum if b["group_by_length"] == "step" else int(b["group_by_length"])
        self.streams = {s: MicroBatchStream(self.data[s][0], self.micro, self.collate,
                                            seed=data_seed + i, group_by_length=group)
                        for i, s in enumerate(sorted({l.stream for l in self.losses}, key=lambda s: s != "train"))}

        self.train_rows = len(self.data["train"][0])
        self.steps_per_epoch = self.train_rows // b["global_size"]
        self.total_steps = cfg["train"]["max_steps"] or max(1, int(cfg["train"]["epochs"] * self.steps_per_epoch))
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        o, s = cfg["optim"], cfg["schedule"]
        self.opt = torch.optim.AdamW(self.params, lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                                     weight_decay=o["weight_decay"], fused=self.device.type == "cuda")
        self.warmup_steps = (s["warmup_steps"] if s.get("warmup_steps") is not None
                             else int(s["warmup_ratio"] * self.total_steps))
        self.sched = get_scheduler(s["type"], self.opt, num_warmup_steps=self.warmup_steps,
                                   num_training_steps=self.total_steps)
        self.snapshot_steps = self._snapshot_steps()
        self.step = 0
        self.counters = {"tokens": 0, "label_tokens": 0, "examples": 0}
        self._stop = None

    # --- setup helpers -------------------------------------------------------------

    def _drift_reference(self, tcfg):
        """A frozen copy of the starting weights, for measuring representation drift."""
        if isinstance(self.teacher, AdapterDisabledTeacher):
            return self.teacher
        if isinstance(self.teacher, FrozenTeacher) and not (tcfg or {}).get("model"):
            return self.teacher
        return FrozenTeacher(student_spec=self.cfg["model"]["init"], device=self.device,
                             dtype=self.cfg["model"]["dtype"], attn_implementation=self.cfg["model"]["attn_implementation"])

    def _snapshot_steps(self) -> list[int]:
        """Steps at which an HF-format snapshot is exported for evaluation: every
        `checkpoint.snapshot_every_epochs` epochs (the final export is separate)."""
        every = self.cfg["checkpoint"].get("snapshot_every_epochs")
        steps, k = [], 1
        while every and (step := round(k * every * self.steps_per_epoch)) < self.total_steps:
            steps.append(step)
            k += 1
        return steps

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _install_signal_handlers(self):
        def handler(signum, frame):
            self._stop = signal.Signals(signum).name
            print(f"received {self._stop}: checkpointing after this step", flush=True)
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, handler)

    def _loss(self, name):
        return next(l for l in self.losses if l.name == name)

    # --- training --------------------------------------------------------------------

    def _subset(self) -> list:
        return [p for _, p in subset_params(self.model, self.cfg["diagnostics"].get("grad_subset", "blocks"))]

    @staticmethod
    def _norm(params) -> float:
        grads = [p.grad for p in params if p.grad is not None]
        return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in grads]))) \
            if grads else 0.0

    def _loss_grad_norms(self, micro: dict, counts: dict) -> dict:
        """Norm of each loss's own gradient for this step (before the update), on the
        diagnostic parameter subset. Each loss gets its own forward/backward pass over
        the step's micro-batches into .grad, so no extra gradient buffers are needed
        (packed runs share a GPU); costs one extra pass per loss."""
        params, norms = self._subset(), {}
        for loss in self.losses:
            self.opt.zero_grad(set_to_none=True)
            for i in range(self.accum):
                batch = self._to_device(micro[loss.stream][i])
                with self._autocast():
                    student = forward(self.model, batch, loss.needs_hidden)
                    teacher = self.teacher(batch, loss.needs_hidden) if loss.needs_teacher else None
                    v = loss(batch, student, teacher) / counts[loss.name]
                if v.requires_grad:
                    v.backward()
            norms[loss.name] = self._norm(params)
        self.opt.zero_grad(set_to_none=True)
        return norms

    def train_step(self, grad_norms: bool = False) -> tuple[dict, dict]:
        micro = {s: [next(stream) for _ in range(self.accum)] for s, stream in self.streams.items()}
        counts = {l.name: max(sum(l.count(mb) for mb in micro[l.stream]), 1.0) for l in self.losses}
        weights = self.weighting.weights()
        values = {l.name: 0.0 for l in self.losses}
        layers = {}
        # With one loss its gradient is the step's gradient: read it after the main pass.
        norms = self._loss_grad_norms(micro, counts) if grad_norms and len(self.losses) > 1 else None
        tokens = label_tokens = examples = 0
        for i in range(self.accum):
            for stream, batches in micro.items():
                batch = self._to_device(batches[i])
                group = [l for l in self.losses if l.stream == stream]
                need_hidden = any(l.needs_hidden for l in group)
                with self._autocast():
                    student = forward(self.model, batch, need_hidden)
                    teacher = self.teacher(batch, need_hidden) if any(l.needs_teacher for l in group) else None
                    total = 0.0
                    for loss in group:
                        v = loss(batch, student, teacher) / counts[loss.name]
                        total = total + weights[loss.name] * v
                        values[loss.name] += float(v.detach())
                        if getattr(loss, "layer_sums", None) is not None:
                            layers[loss.name] = layers.get(loss.name, 0) + loss.layer_sums.cpu() / counts[loss.name]
                total.backward()
                if stream == "train":
                    tokens += int(batch["attention_mask"].sum())
                    label_tokens += int((batch["labels"][:, 1:] != IGNORE).sum())
                    examples += batch["input_ids"].shape[0]
        total_subset = self._norm(self._subset()) if grad_norms else None   # before clipping
        if grad_norms and norms is None:
            norms = {self.losses[0].name: total_subset / (weights[self.losses[0].name] or 1.0)}
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["optim"]["max_grad_norm"])
        if not (math.isfinite(float(grad_norm)) and all(math.isfinite(v) for v in values.values())):
            # Numerical failure: stop before the update would corrupt the weights. The last
            # resumable checkpoint is intact; the job fails loudly (no resubmission).
            raise FloatingPointError(f"non-finite loss or gradient at step {self.step + 1}: "
                                     f"losses {values}, grad norm {float(grad_norm)}")
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        if self.teacher is not None:
            self.teacher.update(self.model)
        self.weighting.observe(values)
        for k, v in (("tokens", tokens), ("label_tokens", label_tokens), ("examples", examples)):
            self.counters[k] += v
        info = {"grad_norm": float(grad_norm), "tokens": tokens, "weights": weights, "layers": layers}
        if norms is not None:
            info["grad"] = self._grad_record(norms, weights, total_subset)
        return values, info

    @staticmethod
    def _grad_record(norms: dict, weights: dict, total: float) -> dict:
        out = {f"grad/{n}": v for n, v in norms.items()}
        out.update({f"grad_weighted/{n}": weights[n] * v for n, v in norms.items()})
        out["grad/total_subset"] = total
        others = [n for n in norms if n != "ce"]
        if "ce" in norms:
            for name in others:
                if norms[name] > 0:
                    out[f"grad/ratio_ce_over_{name}"] = norms["ce"] / norms[name]   # lambda at which they match
            if len(others) == 1 and norms[others[0]] > 0 and weights[others[0]] > 0 and norms["ce"] > 0:
                # ||g_ce + w g_r||^2 = ||g_ce||^2 + w^2 ||g_r||^2 + 2 w <g_ce, g_r>. The subtraction
                # cancels to rounding noise when w ||g_r|| << ||g_ce|| (e.g. the first steps, where
                # g_r ~ 0), so the cosine is only recorded when the weighted anchor gradient is at
                # least 1e-3 of the CE gradient.
                name, w = others[0], weights[others[0]]
                if w * norms[name] >= 1e-3 * weights["ce"] * norms["ce"]:
                    dot = (total ** 2 - (weights["ce"] * norms["ce"]) ** 2 - (w * norms[name]) ** 2) / (2 * weights["ce"] * w)
                    out[f"grad/cos_ce_{name}"] = max(-1.0, min(1.0, dot / (norms["ce"] * norms[name])))
        return out

    def fit(self) -> Path:
        final = self.run_dir / "final"
        if self.cfg["resume"] and (final / "ckallm_run.json").exists():
            print(f"{self.run_dir.name} already finished: {final}", flush=True)
            return final
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg["resume"]:
            self.resume()
        info = self._write_run_info()
        self.loggers = build_loggers(self.cfg.get("loggers"), cfg=self.cfg, run_dir=self.run_dir, info=info)
        self._install_signal_handlers()
        try:
            final = self._train_loop()
        except (TimeLimitExit, HoldExit):
            for logger in self.loggers:
                logger.finish()
            raise
        except BaseException:
            for logger in self.loggers:
                logger.finish(failed=True)
            raise
        for logger in self.loggers:
            logger.finish()
        return final

    def _train_loop(self) -> Path:
        cfg = self.cfg
        log_every, eval_every, ckpt_every = cfg["log"]["every"], cfg["eval"]["every"], cfg["checkpoint"]["every"]
        grad_every = cfg["diagnostics"].get("grad_norms_every") or 0
        if self.step == 0 and cfg["eval"].get("at_start"):
            self.evaluate()   # the starting model: the reference point of every trajectory
        if (pause := self._pause_step()) is not None and pause <= self.step:
            raise HoldExit(f"{PAUSE_FILE} {pause}")   # (re)started at or past its pause step: nothing to do
        window_start, window_tokens, window_steps = time.time(), 0, 0
        while self.step < self.total_steps:
            values, info = self.train_step(grad_norms=bool(grad_every) and self.step % grad_every == 0)
            self.step += 1
            window_tokens += info["tokens"]
            window_steps += 1
            if self.step % log_every == 0 or self.step in (1, self.total_steps) or "grad" in info:
                elapsed = max(time.time() - window_start, 1e-9)
                weights = info["weights"]
                row = {"lr": self.sched.get_last_lr()[0],
                       **{f"train/{k}": v for k, v in values.items()},
                       **{f"train_weighted/{k}": weights[k] * v for k, v in values.items()},
                       "train/total": sum(weights[k] * v for k, v in values.items()),
                       **{f"weight/{k}": v for k, v in weights.items()},
                       "grad_norm": info["grad_norm"], "tokens_per_s": window_tokens / elapsed,
                       "s_per_step": elapsed / window_steps, **self._position(), **self._memory(),
                       **info.get("grad", {})}
                for name, per_layer in info["layers"].items():
                    row.update({f"layers/{name}/L{k}": float(v)
                                for k, v in zip(self._loss(name).layers, per_layer.tolist())})
                if isinstance(self.teacher, EMATeacher):
                    row["teacher/ema_decay"] = self.teacher.decay
                self.record(row)
                window_start, window_tokens, window_steps = time.time(), 0, 0
            last = self.step == self.total_steps
            if not last and ((eval_every and self.step % eval_every == 0) or self.step in self.snapshot_steps):
                self.evaluate()
            if self.step in self.snapshot_steps:
                self.export(self.run_dir / "snapshots" / f"step_{self.step:07d}")
            if not last and ckpt_every and self.step % ckpt_every == 0:
                self.save_checkpoint()
            if self._stop and not last:
                self.save_checkpoint()
                self.record({"event": f"stopped on {self._stop}; resumable checkpoint at step {self.step}"})
                raise TimeLimitExit(self._stop)
            if not last and self.step % log_every == 0 and HOLD.exists():
                self.save_checkpoint()
                self.record({"event": f"held ({HOLD} exists); resumable checkpoint at step {self.step}"})
                raise HoldExit(str(HOLD))
            if not last and (pause := self._pause_step()) is not None and self.step >= pause:
                self.save_checkpoint()
                self.record({"event": f"paused ({PAUSE_FILE} {pause}); resumable checkpoint at step {self.step}"})
                raise HoldExit(f"{PAUSE_FILE} {pause}")
        self.evaluate()
        final = self.export(self.run_dir / "final")
        if not self.cfg["checkpoint"].get("keep_after_export", False):
            # resumable state (~18 GB for full fine-tuning) is only needed until the export
            shutil.rmtree(self.run_dir / "checkpoints", ignore_errors=True)
        return final

    def _pause_step(self) -> int | None:
        """The step in <run dir>/PAUSE_AT, read every step (a stat on NFS every few seconds)."""
        path = self.run_dir / PAUSE_FILE
        return int(path.read_text()) if path.exists() else None

    def _position(self) -> dict:
        out = {"epoch": self.counters["examples"] / self.train_rows, "tokens_seen": self.counters["tokens"],
               "label_tokens_seen": self.counters["label_tokens"], "examples_seen": self.counters["examples"]}
        if "train" in self.streams:
            out.update({"data/epoch": self.streams["train"].epoch, "data/batch": self.streams["train"].offset})
        return out

    def _memory(self) -> dict:
        if self.device.type != "cuda":
            return {}
        return {"mem/max_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
                "mem/max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30}

    # --- evaluation ------------------------------------------------------------------

    def _eval_batches(self, ds, indices: list[int]):
        """Fixed micro-batches over `indices`, longest first (little padding).
        eval.max_batches > 0 scores a fixed random subset instead (smoke tests)."""
        max_batches = self.cfg["eval"].get("max_batches")
        if max_batches:
            indices = sorted(np.random.default_rng(0).permutation(indices)[:max_batches * self.micro].tolist())
        lengths = ds["length"] if "length" in ds.column_names else [len(r) for r in ds["input_ids"]]
        order = sorted(indices, key=lambda i: -lengths[i])
        for i in range(0, len(order), self.micro):
            cols = ds[order[i:i + self.micro]]
            yield self.collate([{"input_ids": a, "labels": b} for a, b in zip(cols["input_ids"], cols["labels"])])

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Each loss on every stream's validation split, separately on its
        development and test halves (and pooled as val/), plus drift diagnostics
        (per-layer CKA to the starting model) on the train stream. Runs on its own
        fixed random stream (losses may subsample tokens), so evaluations are
        identical at every step and never change the training trajectory."""
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(0)
            return self._evaluate()

    def _evaluate(self) -> dict:
        self.model.eval()
        out = {}
        for stream in [*self.streams, *self.eval_only]:
            val = self.data[stream][1]
            if len(val) < 2:
                continue
            group = [l for l in self.losses if l.stream == stream] if stream in self.streams else [self.eval_ce]
            sums = {h: {l.name: 0.0 for l in group} for h in ("dev", "test")}
            counts = {h: {l.name: 0.0 for l in group} for h in ("dev", "test")}
            drift = {"drift": [None, 0], "drift_teacher": [None, 0]}
            diagnose = self.reference is not None and stream == "train"
            for half, indices in eval_halves(len(val)).items():
                for batch in self._eval_batches(val, indices):
                    batch = self._to_device(batch)
                    need_hidden = any(l.needs_hidden for l in group) or diagnose
                    with self._autocast():
                        student = forward(self.model, batch, need_hidden)
                        teacher = self.teacher(batch, need_hidden) if any(l.needs_teacher for l in group) else None
                        for loss in group:
                            sums[half][loss.name] += float(loss(batch, student, teacher))
                            counts[half][loss.name] += loss.count(batch)
                        if diagnose:
                            ref = self.reference(batch, True)
                            _accumulate(drift["drift"], self._drift(batch, student, ref))
                            if isinstance(self.teacher, EMATeacher):   # how far the moving teacher has gone
                                t = teacher if teacher is not None else self.teacher(batch, True)
                                _accumulate(drift["drift_teacher"], self._drift(batch, t, ref))
            for name in sums["dev"]:
                for half in ("dev", "test"):
                    out[f"{half}/{stream}/{name}"] = sums[half][name] / max(counts[half][name], 1.0)
                out[f"val/{stream}/{name}"] = ((sums["dev"][name] + sums["test"][name])
                                               / max(counts["dev"][name] + counts["test"][name], 1.0))
            for prefix, (total, n) in drift.items():
                if n:
                    per_layer = (total / n).tolist()
                    out[f"{prefix}/cka_mean"] = float(np.mean(per_layer[1:]))
                    out.update({f"{prefix}/cka_layer{k}": v for k, v in enumerate(per_layer)})
        self.model.train()
        self.record(out)
        return out

    @staticmethod
    def _drift(batch, student, reference) -> torch.Tensor:
        """Per-layer linear CKA (student vs starting model), averaged over sequences."""
        mask = batch["attention_mask"].bool()
        valid = mask.sum(1) >= 2
        return torch.stack([masked_linear_cka(hs, hr, mask)[valid].mean()
                            for hs, hr in zip(student.hidden_states, reference.hidden_states)]).float().cpu()

    # --- logging, checkpoints, export -------------------------------------------------

    def record(self, row: dict) -> None:
        row = {"step": self.step, "time": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        for logger in getattr(self, "loggers", []):
            logger.log(row, self.step)
        quiet = ("drift/cka_layer", "drift_teacher/cka_layer", "weight/", "layers/", "mem/", "train_weighted/",
                 "data/", "dev/", "test/", "grad_weighted/", "label_tokens", "examples")
        shown = {k: v for k, v in row.items() if not k.startswith(quiet)}
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in shown.items()), flush=True)

    def _data_record(self) -> dict:
        out = {}
        for s, (_, _, manifest) in self.data.items():
            cfg = manifest["config"]
            out[s] = {"name": manifest["name"], "processed_dir": manifest.get("dir"), "source": cfg.get("source"),
                      "select": cfg.get("select"), "format": cfg.get("format"), "max_length": cfg.get("max_length"),
                      "splits": manifest["splits"], "role": "eval-only" if s in self.eval_only else "train"}
        return out

    def _write_run_info(self) -> dict:
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
        env = environment()
        diff = env["git"].pop("diff")
        if diff:   # uncommitted changes the run started with
            (self.run_dir / f"code-{env['git']['diff_sha256']}.diff").write_text(diff)
        template = self.tokenizer.chat_template or ""
        info = {"run_name": self.cfg["run_name"], "config_fingerprint": fingerprint(self.cfg),
                "code_commit": env["git"]["commit"], **env, "seeds": self.seeds, "determinism": self.determinism,
                "model_init": describe_spec(self.cfg["model"]["init"]),
                "tokenizer": {**describe_spec(self.cfg["model"]["init"]),
                              "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest()[:16]},
                "teacher": self.teacher_cfg, "resumed_at_step": self.step,
                "schedule": {"total_steps": self.total_steps, "steps_per_epoch": self.steps_per_epoch,
                             "warmup_steps": self.warmup_steps, "snapshot_steps": self.snapshot_steps,
                             "accumulation": self.accum, "global_batch": self.cfg["batch"]["global_size"]},
                "total_steps": self.total_steps, "accumulation": self.accum,
                "trainable_params": sum(p.numel() for p in self.params), "data": self._data_record(),
                "started": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(self.run_dir / "run_info.jsonl", "a") as f:
            f.write(json.dumps(info, default=str) + "\n")
        return info

    def save_checkpoint(self) -> Path:
        ckpts = self.run_dir / "checkpoints"
        final = ckpts / f"step_{self.step:07d}"
        tmp = final.with_name(final.name + ".partial")
        tmp.mkdir(parents=True, exist_ok=True)
        state = {
            "step": self.step, "counters": dict(self.counters),
            "model": {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
            "optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
            "streams": {s: st.state_dict() for s, st in self.streams.items()},
            "weighting": self.weighting.state_dict(),
            "teacher": self.teacher.state_dict() if self.teacher is not None else {},
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        torch.save(state, tmp / "state.pt")
        if final.exists():   # the same step saved twice (a signal right after a periodic save)
            shutil.rmtree(final)
        tmp.rename(final)
        for old in sorted(p for p in ckpts.glob("step_*") if not p.name.endswith(".partial"))[:-self.cfg["checkpoint"]["keep"]]:
            shutil.rmtree(old)
        return final

    def resume(self) -> bool:
        ckpts = sorted(p for p in (self.run_dir / "checkpoints").glob("step_*") if not p.name.endswith(".partial"))
        if not ckpts:
            return False
        state = torch.load(ckpts[-1] / "state.pt", map_location="cpu", weights_only=False)  # our own file
        params = dict(self.model.named_parameters())
        for name, tensor in state["model"].items():
            params[name].data.copy_(tensor)
        self.opt.load_state_dict(state["optimizer"])
        self.sched.load_state_dict(state["scheduler"])
        for s, st in state["streams"].items():
            self.streams[s].load_state_dict(st)
        self.weighting.load_state_dict(state["weighting"])
        if self.teacher is not None:
            self.teacher.load_state_dict(state["teacher"])
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        self.step = state["step"]
        self.counters = dict(state.get("counters", self.counters))
        print(f"resumed from {ckpts[-1]} at step {self.step}", flush=True)
        return True

    def export(self, dest: Path) -> Path:
        """dest: bf16 Hugging Face model + tokenizer (with chat template) +
        ckallm_run.json. LoRA runs also keep their adapter in dest/adapter.
        Snapshots (anything but run_dir/final) export a copy; training continues."""
        is_final = dest == self.run_dir / "final"
        model = self.model if is_final else copy.deepcopy(self.model)
        tmp = dest.with_name(dest.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        if hasattr(model, "merge_and_unload"):   # LoRA: keep the adapter, export merged weights
            model.save_pretrained(self.run_dir / "adapter" if is_final else tmp / "adapter")
            model = model.merge_and_unload()
        if getattr(model, "is_gradient_checkpointing", False):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.to(torch.bfloat16).save_pretrained(tmp)
        make_config_portable(tmp)
        save_tokenizer(self.tokenizer, tmp, self.cfg["model"]["init"])
        summary = {"run_name": self.cfg["run_name"], "steps": self.step, "total_steps": self.total_steps,
                   **self._position(), "config": self.cfg, "config_fingerprint": fingerprint(self.cfg),
                   "code_commit": git_commit(),
                   "data": {s: {"name": d[2]["name"], "rows": d[2]["rows"]} for s, d in self.data.items()},
                   "finished": datetime.datetime.now().isoformat(timespec="seconds")}
        (tmp / "ckallm_run.json").write_text(json.dumps(summary, indent=1) + "\n")
        del model
        if dest.exists():
            shutil.rmtree(dest)
        tmp.rename(dest)
        print(f"saved {dest}", flush=True)
        self._submit_evals(is_final)
        return dest

    def _submit_evals(self, is_final: bool) -> None:
        """sbatch OLMES jobs for a fresh export (`auto_eval:` in the config).
        A failed submission is logged, never fatal: scripts/experiment.py
        submits missing evaluations later."""
        spec = self.cfg.get("auto_eval") or {}
        jobs = list(spec.get("jobs", []))
        for start, extra in (spec.get("jobs_from_step") or {}).items():   # e.g. more tasks from the midpoint on
            if is_final or self.step >= int(start):
                jobs += list(extra)
        if is_final:
            jobs += list(spec.get("final_jobs", []))
        if not jobs or not shutil.which("sbatch"):
            return
        model = self.cfg["run_name"] if is_final else f"{self.cfg['run_name']}@{self.step}"
        for args in jobs:
            args = args.split() if isinstance(args, str) else list(args)
            cmd = ["sbatch", "--parsable", f"--job-name=olmes-{model}", "slurm/run_olmes.sbatch", model, *args]
            out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            row = {"model": model, "step": self.step, "args": args, "returncode": out.returncode,
                   "job": out.stdout.strip().split(";")[0] or None, "error": out.stderr.strip() or None,
                   "time": datetime.datetime.now().isoformat(timespec="seconds")}
            with open(self.run_dir / "evals.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"eval {model} {' '.join(args)}: {row['job'] or row['error']}", flush=True)


def _accumulate(slot: list, value) -> None:
    slot[0] = value if slot[0] is None else slot[0] + value
    slot[1] += 1
