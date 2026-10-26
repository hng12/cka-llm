"""Where does a training step spend its time? Runs a few real steps of any config
(on the smoke data slice) and prints wall-clock per step, the share spent
waiting on data, and the top GPU/CPU operators.

    python scripts/profile_train.py configs/train/sft.yaml
    python scripts/profile_train.py configs/train/sft.yaml --set batch.micro_size=16 \\
        model.gradient_checkpointing=false batch.group_by_length=8
"""

import argparse
import tempfile
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from ckallm.config import load_config
from ckallm.training import Trainer


class Timed:
    """Wraps a batch stream to measure time spent producing batches."""

    def __init__(self, stream):
        self.stream, self.seconds = stream, 0.0

    def __iter__(self):
        return self

    def __next__(self):
        t = time.perf_counter()
        out = next(self.stream)
        self.seconds += time.perf_counter() - t
        return out


PROFILE = ["data.train=configs/data/tulu3_sft_smoke.yaml", "train.max_steps=100",
           "diagnostics.drift=false", "resume=false"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    args = p.parse_args()

    cfg = load_config(args.config, PROFILE + args.set)
    trainer = Trainer(cfg, Path(tempfile.mkdtemp()))
    trainer.streams = {name: Timed(stream) for name, stream in trainer.streams.items()}

    for _ in range(args.warmup):
        trainer.train_step()
    torch.cuda.synchronize()
    for stream in trainer.streams.values():
        stream.seconds = 0.0
    tokens, t0 = 0, time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.steps):
            tokens += trainer.train_step()[1]["tokens"]
        torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) / args.steps
    print(f"\n{args.config} {' '.join(args.set)}")
    data = sum(st.seconds for st in trainer.streams.values()) / args.steps
    print(f"step {wall:.2f} s | {tokens / args.steps / wall:.0f} tok/s | data {data:.2f} s/step"
          f" | peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15, max_name_column_width=60))
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10, max_name_column_width=60))


if __name__ == "__main__":
    main()
