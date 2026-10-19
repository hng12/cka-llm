"""Cache model weights at their pinned commits so GPU jobs can run offline.

    python scripts/download_model.py                 # every hub model in the registry
    python scripts/download_model.py base sft        # selected entries
"""

import argparse
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

REGISTRY = Path(__file__).resolve().parents[1] / "configs" / "models" / "registry.yaml"


def main():
    registry = yaml.safe_load(REGISTRY.read_text())
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", help=f"registry entries (default: all with a repo)")
    names = p.parse_args().names or [n for n, m in registry.items() if "repo" in m]
    for name in names:
        m = registry[name]
        path = snapshot_download(
            m["repo"],
            revision=m["revision"],
            allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"],
        )
        print(f"{name}: {m['repo']}@{m['revision'][:12]} -> {path}", flush=True)


if __name__ == "__main__":
    main()
