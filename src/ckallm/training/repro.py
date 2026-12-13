"""Reproducibility: every random seed a run uses, determinism settings, and a
record of the exact code, libraries, hardware, model and data behind a run.

    seeds = seed_everything(cfg)          # {"python": 0, "numpy": 0, ..., "data_order": 0}
    determinism = configure_determinism(cfg["determinism"])
    info = environment()                  # versions, GPU, git commit + uncommitted diff

Seeds. One `seed` drives the Python, NumPy, PyTorch (CPU) and CUDA generators;
`data_seed` (default: seed) drives the order of training examples, so runs of
different methods with the same seed see identical batches (paired
comparisons). Data loading happens in the training process (no worker
processes), so there is no separate worker seed; the data-loader seed is the
data-order seed. Random token subsampling inside losses (cka max_tokens) uses
the PyTorch generators, which checkpoints save and restore.

Determinism (`determinism:` in a train config):
    algorithms: false   PyTorch's fastest kernels (default)
    algorithms: true    torch.use_deterministic_algorithms + deterministic cuBLAS
                        workspace (CUBLAS_WORKSPACE_CONFIG) and cuDNN
    warn_only: true     ops without a deterministic implementation warn instead of failing
Operations that stay nondeterministic, and the speed cost, are measured by
scripts/check_determinism.py and recorded in results/checks/determinism.json.
"""

import hashlib
import importlib.metadata
import os
import platform
import random
import socket
import subprocess
import sys

import numpy as np
import torch

from ckallm.paths import ROOT

LIBRARIES = ["torch", "transformers", "tokenizers", "datasets", "numpy", "peft", "accelerate", "safetensors",
             "huggingface-hub", "wandb", "pyarrow"]


def seed_everything(cfg: dict) -> dict:
    """Seed every generator from cfg["seed"] and return what was used."""
    seed = int(cfg["seed"])
    data_seed = seed if cfg.get("data_seed") is None else int(cfg["data_seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)   # lazily applied to every GPU
    return {"python": seed, "numpy": seed, "torch": seed, "cuda": seed,
            "data_order": data_seed, "data_loader": data_seed}


def configure_determinism(spec: dict | None) -> dict:
    """Apply `determinism:` settings; returns them as recorded in run_info."""
    spec = {"algorithms": False, "warn_only": True, **(spec or {})}
    if spec["algorithms"]:
        # Must be set before the first cuBLAS call in the process.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(bool(spec["algorithms"]), warn_only=spec["warn_only"])
    torch.backends.cudnn.deterministic = bool(spec["algorithms"])
    torch.backends.cudnn.benchmark = False
    return {**spec, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "torch_deterministic": torch.are_deterministic_algorithms_enabled()}


def _git(*args) -> str | None:
    out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


CODE_DIRS = ["src", "scripts", "configs", "slurm", "tests", "pyproject.toml", "uv.lock", "env.sh"]


def git_state() -> dict:
    """Commit, whether the tree is dirty, and the uncommitted changes as one diff:
    tracked files (git diff HEAD) plus untracked source files (as new-file diffs),
    so a run started from uncommitted code can be reproduced exactly."""
    commit = (_git("rev-parse", "HEAD") or "").strip() or None
    diff = _git("diff", "HEAD", "--", *CODE_DIRS) or ""
    untracked = (_git("ls-files", "--others", "--exclude-standard", "--", *CODE_DIRS) or "").split()
    for path in sorted(untracked):
        out = subprocess.run(["git", "-C", str(ROOT), "diff", "--no-index", "--", "/dev/null", path],
                             capture_output=True, text=True)
        diff += out.stdout   # exit code 1 means "differs", as expected for a new file
    return {"commit": commit, "dirty": bool(diff), "untracked_files": len(untracked),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16] if diff else None, "diff": diff}


def library_versions() -> dict:
    out = {"python": platform.python_version()}
    for lib in LIBRARIES:
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            pass
    out["cuda"] = torch.version.cuda
    out["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return out


def hardware() -> dict:
    info = {"host": socket.gethostname(), "platform": platform.platform(), "cpus": os.cpu_count(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "argv": sys.argv,
            "runs_sharing_gpu": int(os.environ.get("CKALLM_RUNS_PER_GPU", "1")),
            "gpu_memory_fraction": os.environ.get("CKALLM_GPU_MEMORY_FRACTION")}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 2**30, 1),
                    gpu_capability=f"{props.major}.{props.minor}")
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                 capture_output=True, text=True)
            info["driver"] = out.stdout.strip().splitlines()[0] if out.returncode == 0 else None
        except (FileNotFoundError, IndexError):
            info["driver"] = None
    return info


def environment() -> dict:
    """Everything about the software and hardware a run used (no secrets: no env vars)."""
    return {"git": git_state(), "libraries": library_versions(), "hardware": hardware()}
