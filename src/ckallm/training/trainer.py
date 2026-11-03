"""Training loop: pluggable data streams, losses, weighting, teachers and adapters.

Everything is driven by one config dict; configs/train/_base.yaml documents
every key. One optimizer step:
  1. draw `accum` micro-batches from each data stream the losses use;
  2. count every loss's units over the whole step (its normaliser);
  3. per micro-batch: student forward (+ teacher forward if needed), each loss
     = sum / step-count, weighted, backward;
  4. clip, step, schedule; update the teacher (e.g. EMA) and the weighting.
Validation, representation-drift diagnostics, resumable checkpoints and the
final export (Hugging Face format + chat template, ready for OLMES) follow.
"""

import contextlib
import datetime
import json
import os
import random
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import get_scheduler

from ckallm.config import resolve_ref
from ckallm.data import MicroBatchStream, PadCollator, load_dataset
from ckallm.losses import WEIGHTINGS, build_losses, masked_linear_cka
from ckallm.models import ADAPTERS, TEACHERS, describe_spec, forward, load_model_from_spec, load_tokenizer_from_spec
from ckallm.models.teachers import AdapterDisabledTeacher, FrozenTeacher
from ckallm.paths import ROOT
from ckallm.training.loggers import build_loggers


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else "uncommitted"


class Trainer:
    def __init__(self, cfg: dict, run_dir: Path):
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise NotImplementedError("multi-process training is not supported yet; OLMo 2 1B fits one GPU")
        self.cfg, self.run_dir = cfg, run_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp_dtype = {"bf16": torch.bfloat16, "fp32": None}[cfg["precision"]]
        torch.backends.cuda.matmul.allow_tf32 = True
        # cuDNN attention builds a new plan for every new sequence length (~44 ms of
        # CPU per backward with dynamic padding), leaving the GPU idle; PyTorch then
        # uses its memory-efficient kernel, which supports padding masks.
        torch.backends.cuda.enable_cudnn_sdp(cfg["model"].get("cudnn_attention", False))
        set_seed(cfg["seed"])

        mcfg = cfg["model"]
        self.tokenizer = load_tokenizer_from_spec(mcfg["init"])
        self.data = {}
        # "train" last, so its chat template is the one left on the tokenizer.
        for stream in sorted((s for s, spec in cfg["data"].items() if spec), key=lambda s: s == "train"):
            self.data[stream] = load_dataset(resolve_ref(cfg["data"][stream], ROOT), self.tokenizer,
                                             build=cfg["build_data"])

        model = load_model_from_spec(mcfg["init"], mcfg["dtype"], mcfg["attn_implementation"])
        if mcfg["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if mcfg.get("adapter"):
            model = ADAPTERS.build(mcfg["adapter"], model=model)
        self.model = model.to(self.device).train()

        self.losses = build_losses(cfg["losses"], num_layers=self.model.config.num_hidden_layers)
        missing = {loss.stream for loss in self.losses} - set(self.data)
        if missing:
            raise ValueError(f"losses use data streams {sorted(missing)} that are not configured under data:")
        self.weighting = WEIGHTINGS.build(cfg["weighting"], losses=self.losses)

        tcfg = cfg.get("teacher") or ({"type": "frozen"} if any(l.needs_teacher for l in self.losses) else None)
        self.teacher = TEACHERS.build(tcfg, student=self.model, student_spec=mcfg["init"],
                                      device=self.device) if tcfg else None
        self.reference = self._drift_reference(tcfg) if cfg["diagnostics"]["drift"] else None

        b = cfg["batch"]
        if b["global_size"] % b["micro_size"]:
            raise ValueError("batch.global_size must be a multiple of batch.micro_size")
        self.micro, self.accum = b["micro_size"], b["global_size"] // b["micro_size"]
        self.collate = PadCollator(self.tokenizer.pad_token_id, multiple_of=b.get("pad_to_multiple_of", 8))
        data_seed = cfg["seed"] if cfg.get("data_seed") is None else cfg["data_seed"]
        # group_by_length "step": sort each optimizer step's examples by length before
        # splitting them into micro-batches. The step's examples (and so, with per-step
        # loss normalisation, its gradient) are unchanged; padding drops sharply.
        group = self.accum if b["group_by_length"] == "step" else int(b["group_by_length"])
        self.streams = {s: MicroBatchStream(self.data[s][0], self.micro, self.collate,
                                            seed=data_seed + i, group_by_length=group)
                        for i, s in enumerate(sorted({l.stream for l in self.losses}, key=lambda s: s != "train"))}

        steps_per_epoch = len(self.data["train"][0]) // b["global_size"]
        self.total_steps = cfg["train"]["max_steps"] or max(1, int(cfg["train"]["epochs"] * steps_per_epoch))
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        o, s = cfg["optim"], cfg["schedule"]
        self.opt = torch.optim.AdamW(self.params, lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                                     weight_decay=o["weight_decay"], fused=self.device.type == "cuda")
        warmup = s["warmup_steps"] if s.get("warmup_steps") is not None else int(s["warmup_ratio"] * self.total_steps)
        self.sched = get_scheduler(s["type"], self.opt, num_warmup_steps=warmup, num_training_steps=self.total_steps)
        self.step = 0

    # --- setup helpers -------------------------------------------------------------

    def _drift_reference(self, tcfg):
        """A frozen copy of the starting weights, for measuring representation drift."""
        if isinstance(self.teacher, AdapterDisabledTeacher):
            return self.teacher
        if isinstance(self.teacher, FrozenTeacher) and not (tcfg or {}).get("model"):
            return self.teacher
        return FrozenTeacher(student_spec=self.cfg["model"]["init"], device=self.device)

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp_dtype)

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    # --- training --------------------------------------------------------------------

    def train_step(self) -> tuple[dict, dict]:
        micro = {s: [next(stream) for _ in range(self.accum)] for s, stream in self.streams.items()}
        counts = {l.name: max(sum(l.count(mb) for mb in micro[l.stream]), 1.0) for l in self.losses}
        weights = self.weighting.weights()
        values = {l.name: 0.0 for l in self.losses}
        tokens = 0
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
                total.backward()
                tokens += int(batch["attention_mask"].sum())
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg["optim"]["max_grad_norm"])
        self.opt.step()
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        if self.teacher is not None:
            self.teacher.update(self.model)
        self.weighting.observe(values)
        return values, {"grad_norm": float(grad_norm), "tokens": tokens, "weights": weights}

    def fit(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        info = self._write_run_info()
        if self.cfg["resume"]:
            self.resume()
        self.loggers = build_loggers(self.cfg.get("loggers"), cfg=self.cfg, run_dir=self.run_dir, info=info)
        try:
            final = self._train_loop()
        except BaseException:
            for logger in self.loggers:
                logger.finish(failed=True)
            raise
        for logger in self.loggers:
            logger.finish()
        return final

    def _train_loop(self) -> Path:
        log_every, eval_every, ckpt_every = (self.cfg["log"]["every"], self.cfg["eval"]["every"],
                                             self.cfg["checkpoint"]["every"])
        window_start, window_tokens = time.time(), 0
        while self.step < self.total_steps:
            values, info = self.train_step()
            self.step += 1
            window_tokens += info["tokens"]
            if self.step % log_every == 0 or self.step in (1, self.total_steps):
                elapsed = time.time() - window_start
                self.record({"lr": self.sched.get_last_lr()[0], **{f"train/{k}": v for k, v in values.items()},
                             **{f"weight/{k}": v for k, v in info["weights"].items()},
                             "grad_norm": info["grad_norm"], "tokens_per_s": window_tokens / max(elapsed, 1e-9),
                             "epoch": self.streams["train"].epoch if "train" in self.streams else None,
                             "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0})
                window_start, window_tokens = time.time(), 0
            if eval_every and self.step % eval_every == 0 and self.step != self.total_steps:
                self.evaluate()
            if ckpt_every and self.step % ckpt_every == 0 and self.step != self.total_steps:
                self.save_checkpoint()
        self.evaluate()
        return self.export()

    # --- evaluation ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Every loss on each stream's validation split, plus drift diagnostics."""
        self.model.eval()
        max_batches = self.cfg["eval"]["max_batches"]
        out = {}
        for stream in self.streams:
            val = self.data[stream][1]
            if len(val) < self.micro:
                continue
            batches = MicroBatchStream(val, self.micro, self.collate, seed=0)
            n = min(max_batches or batches.batches_per_epoch, batches.batches_per_epoch)
            group = [l for l in self.losses if l.stream == stream]
            sums, counts = {l.name: 0.0 for l in group}, {l.name: 0.0 for l in group}
            drift_sum, drift_n = None, 0
            for _ in range(n):
                batch = self._to_device(next(batches))
                need_hidden = any(l.needs_hidden for l in group) or (self.reference is not None and stream == "train")
                with self._autocast():
                    student = forward(self.model, batch, need_hidden)
                    teacher = self.teacher(batch, need_hidden) if any(l.needs_teacher for l in group) else None
                    for loss in group:
                        sums[loss.name] += float(loss(batch, student, teacher))
                        counts[loss.name] += loss.count(batch)
                    if self.reference is not None and stream == "train":
                        ref = self.reference(batch, True)
                        d = self._drift(batch, student, ref)
                        drift_sum = d if drift_sum is None else drift_sum + d
                        drift_n += 1
            out.update({f"val/{stream}/{k}": sums[k] / max(counts[k], 1.0) for k in sums})
            if drift_n:
                per_layer = (drift_sum / drift_n).tolist()
                out["drift/cka_mean"] = float(np.mean(per_layer[1:]))
                out.update({f"drift/cka_layer{k}": v for k, v in enumerate(per_layer)})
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
        shown = {k: v for k, v in row.items() if not k.startswith(("drift/cka_layer", "weight/"))}
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in shown.items()), flush=True)

    def _write_run_info(self) -> dict:
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
        info = {"code_commit": git_commit(), "host": socket.gethostname(),
                "gpu": torch.cuda.get_device_name() if self.device.type == "cuda" else None,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "model_init": describe_spec(self.cfg["model"]["init"]),
                "total_steps": self.total_steps, "accumulation": self.accum,
                "trainable_params": sum(p.numel() for p in self.params),
                "data": {s: d[2]["splits"] | {"name": d[2]["name"]} for s, d in self.data.items()},
                "started": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(self.run_dir / "run_info.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")
        return info

    def save_checkpoint(self) -> Path:
        ckpts = self.run_dir / "checkpoints"
        final = ckpts / f"step_{self.step:07d}"
        tmp = final.with_name(final.name + ".partial")
        tmp.mkdir(parents=True, exist_ok=True)
        state = {
            "step": self.step,
            "model": {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
            "optimizer": self.opt.state_dict(), "scheduler": self.sched.state_dict(),
            "streams": {s: st.state_dict() for s, st in self.streams.items()},
            "weighting": self.weighting.state_dict(),
            "teacher": self.teacher.state_dict() if self.teacher is not None else {},
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        torch.save(state, tmp / "state.pt")
        tmp.rename(final)
        for old in sorted(p for p in ckpts.glob("step_*") if not p.name.endswith(".partial"))[:-self.cfg["checkpoint"]["keep"]]:
            for f in old.iterdir():
                f.unlink()
            old.rmdir()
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
        print(f"resumed from {ckpts[-1]} at step {self.step}", flush=True)
        return True

    def export(self) -> Path:
        """run_dir/final: bf16 Hugging Face model + tokenizer (with chat template).
        LoRA runs also keep their adapter in run_dir/adapter."""
        model = self.model
        if hasattr(model, "merge_and_unload"):
            model.save_pretrained(self.run_dir / "adapter")
            model = model.merge_and_unload()
        if getattr(model, "is_gradient_checkpointing", False):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        final = self.run_dir / "final"
        model.to(torch.bfloat16).save_pretrained(final)
        self.tokenizer.save_pretrained(final)
        summary = {"steps": self.step, "config": self.cfg, "code_commit": git_commit(),
                   "data": {s: {"name": d[2]["name"], "rows": d[2]["rows"]} for s, d in self.data.items()},
                   "finished": datetime.datetime.now().isoformat(timespec="seconds")}
        (final / "ckallm_run.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(f"saved {final}", flush=True)
        return final
