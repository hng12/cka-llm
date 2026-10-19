"""Which base weights was a fine-tuned model trained from?

Reports the median per-tensor cosine between the fine-tuned weights and each
candidate base revision (norm weights excluded: they start at 1 in every run).
A true parent scores ~0.99; an independent training run scores ~0.00.

    python scripts/check_lineage.py
        # official OLMo-2-0425-1B-SFT vs main / stage-1 final / stage-2 final

Downloads go to node-local scratch (~21 GB), not the project HF cache.
"""

import argparse
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

BASE = "allenai/OLMo-2-0425-1B"
CANDIDATES = ["main", "stage1-step1907359-tokens4001B", "stage2-ingredient3-step23852-tokens51B"]


def fetch(repo: str, revision: str, cache_dir: str) -> Path:
    return Path(snapshot_download(repo, revision=revision, cache_dir=cache_dir,
                                  allow_patterns=["*.safetensors", "pytorch_model.bin"]))


def load_tensors(path: Path) -> dict:
    """Lazy {name: () -> tensor} so a 6 GB fp32 checkpoint never sits in memory twice."""
    files = sorted(path.glob("*.safetensors"))
    if not files:
        sd = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        return {k: (lambda v=v: v) for k, v in sd.items()}
    out = {}
    for f in files:
        h = safe_open(f, "pt")
        out.update({k: (lambda h=h, k=k: h.get_tensor(k)) for k in h.keys()})
    return out


def median_cosine(a: dict, b: dict) -> float:
    cos = []
    for k in a:
        if "norm" in k:
            continue
        x, y = a[k]().double().flatten(), b[k]().double().flatten()
        cos.append((x @ y / (x.norm() * y.norm())).item())
    return torch.tensor(cos).median().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--finetuned", default="allenai/OLMo-2-0425-1B-SFT")
    p.add_argument("--base", default=BASE)
    p.add_argument("--candidates", nargs="+", default=CANDIDATES)
    p.add_argument("--cache-dir", default=f"/tmp/{os.environ.get('USER', 'user')}/lineage_cache")
    args = p.parse_args()

    ft = load_tensors(fetch(args.finetuned, "main", args.cache_dir))
    for rev in args.candidates:
        cand = load_tensors(fetch(args.base, rev, args.cache_dir))
        assert cand.keys() == ft.keys(), f"parameter names differ for {rev}"
        print(f"{args.finetuned} vs {args.base}@{rev}: median cosine {median_cosine(ft, cand):.4f}", flush=True)


if __name__ == "__main__":
    main()
