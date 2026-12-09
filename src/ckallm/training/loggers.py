"""Experiment loggers (`loggers:` in a train config) and descriptive run names.

The trainer always writes checkpoints/<run>/metrics.jsonl; loggers listed here
receive the same rows. Add one with @LOGGERS.register("name").

    loggers:
      - {type: wandb, entity: henry-ng-yale-university, project: cka}

describe_run(cfg) turns a config into a readable name, e.g.
    "SFT+CKA(0.1, all) | tulu3_sft 100k | lr 2e-05, 1 ep | seed 0"
and run_group(cfg) is the same without the seed, so seeds of one setup group.
"""

import os
from pathlib import Path

from ckallm.config import fingerprint, resolve_ref
from ckallm.paths import ROOT
from ckallm.registry import Registry

LOGGERS = Registry("logger")
DISPLAY = {"kl": "KL", "mse": "MSE", "cosine": "Cos", "cka": "CKA", "lora": "LoRA"}


# --- run names -----------------------------------------------------------------

def _loss_tag(spec: dict) -> str:
    t, w = spec["type"], spec.get("weight", 1.0)
    if t == "ce" and spec.get("stream", "train") == "train":
        return "SFT"
    if t == "ce":   # replay: cross-entropy on another stream
        return f"CE({w:g})@{spec['stream']}"
    args = [f"{w:g}"]
    if t in ("cka", "mse", "cosine"):
        args.append(str(spec.get("layers", "all")))
        if spec.get("positions", "all") != "all":
            args.append(f"pos={spec['positions']}")
    if t == "cka" and spec.get("granularity", "sequence") != "sequence":
        args.append(spec["granularity"])
    if t == "mse" and spec.get("normalize", "none") != "none":
        args.append("rel")
    if t == "kl":
        if spec.get("temperature", 1.0) != 1.0:
            args.append(f"T={spec['temperature']:g}")
        if spec.get("direction", "forward") != "forward":
            args.append(spec["direction"])
    stream = f"@{spec['stream']}" if spec.get("stream", "train") != "train" else ""
    return f"{DISPLAY.get(t, t)}({', '.join(args)}){stream}"


def _data_tag(spec) -> str:
    cfg = resolve_ref(spec, ROOT)
    n = (cfg.get("select") or {}).get("num_examples")
    size = "" if n is None else f" {n // 1000}k" if n >= 1000 and n % 1000 == 0 else f" {n}"
    return f"{cfg['name']}{size}"


def run_group(cfg: dict) -> str:
    """Everything that defines the setup except the seed."""
    method = "+".join(_loss_tag(s) for s in cfg["losses"])
    if (cfg.get("weighting") or {}).get("type", "fixed") != "fixed":
        method += f" [{cfg['weighting']['type']}]"
    adapter = (cfg["model"].get("adapter") or {})
    if adapter:
        method = f"{DISPLAY.get(adapter['type'], adapter['type'])}-r{adapter.get('r', '?')} {method}"
    teacher = cfg.get("teacher") or {}
    if teacher.get("type") == "ema":
        method += f" teacher=EMA({teacher.get('decay', 0.999)})"
    elif teacher.get("type") == "frozen" and teacher.get("model"):
        model = teacher["model"]
        model = model.get("repo") or model.get("path") if isinstance(model, dict) else model
        method += f" teacher={Path(str(model)).name}"
    data = " + ".join(_data_tag(spec) for name, spec in sorted(cfg["data"].items(), key=lambda kv: kv[0] != "train")
                      if spec)
    length = f"{cfg['train']['max_steps']} steps" if cfg["train"].get("max_steps") else f"{cfg['train']['epochs']:g} ep"
    return f"{method} | {data} | lr {cfg['optim']['lr']:g}, {length}"


def describe_run(cfg: dict) -> str:
    seed = f"seed {cfg['seed']}"
    if cfg.get("data_seed") is not None and cfg["data_seed"] != cfg["seed"]:
        seed += f", data seed {cfg['data_seed']}"
    return f"{run_group(cfg)} | {seed}"


# --- loggers -------------------------------------------------------------------

class Logger:
    def log(self, row: dict, step: int) -> None:
        raise NotImplementedError

    def finish(self, failed: bool = False) -> None:
        pass


@LOGGERS.register("wandb")
class WandbLogger(Logger):
    """Weights & Biases. Sends metrics, the run config and system stats only (no
    code, checkpoints or data). Resumed runs continue the same wandb run. If the
    node has no wandb login, logs offline instead (sync later: `wandb sync <dir>`)
    rather than killing the training job.

    mode: online | offline | disabled (the WANDB_MODE environment variable wins).
    """

    def __init__(self, project: str, entity: str | None = None, mode: str = "online", tags=(),
                 name: str | None = None, *, cfg: dict, run_dir: Path, info: dict):
        import wandb

        self.wandb = wandb
        id_file = run_dir / "wandb_run_id"
        run_id = id_file.read_text().strip() if id_file.exists() else f"{cfg['run_name']}-{fingerprint(cfg)[:8]}"
        method_tags = [s["type"] for s in cfg["losses"]] + ([cfg["model"]["adapter"]["type"]]
                                                            if cfg["model"].get("adapter") else [])
        kwargs = dict(entity=entity, project=project, id=run_id, resume="allow", dir=str(run_dir),
                      name=(name or describe_run(cfg))[:128], group=run_group(cfg)[:128], job_type="train",
                      tags=sorted(set(method_tags) | set(tags)), config={**cfg, "run_info": info},
                      notes=f"local run dir: {run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}",
                      settings=wandb.Settings(save_code=False))
        mode = os.environ.get("WANDB_MODE", mode)
        try:
            self.run = wandb.init(mode=mode, **kwargs)
        except Exception as e:   # typically: no API key on this node
            print(f"wandb {mode} init failed ({e}); logging offline to {run_dir}/wandb. "
                  f"Sync later with: wandb sync {run_dir}/wandb/offline-run-*", flush=True)
            self.run = wandb.init(mode="offline", **kwargs)
        id_file.write_text(self.run.id + "\n")

    def log(self, row: dict, step: int) -> None:
        self.run.log({k: v for k, v in row.items() if isinstance(v, (int, float)) and k != "step"}, step=step)

    def finish(self, failed: bool = False) -> None:
        self.run.finish(exit_code=1 if failed else 0)


def build_loggers(specs, *, cfg: dict, run_dir: Path, info: dict) -> list[Logger]:
    return [LOGGERS.build(spec, cfg=cfg, run_dir=run_dir, info=info) for spec in (specs or [])]
