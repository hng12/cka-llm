"""Repository locations, so code never depends on the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"                # datasets: raw/ downloads, processed/ tokenised
CHECKPOINTS = ROOT / "checkpoints"  # post-trained models, one dir per run
RESULTS = ROOT / "results"          # benchmark outputs
