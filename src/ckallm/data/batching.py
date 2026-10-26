"""Deterministic, resumable micro-batch streams.

Each epoch is a permutation drawn from (seed, epoch), so every run with the same
data seed sees the same examples in the same order: methods compared at one
seed are paired. With several processes, rank r takes every world-th example.
The stream's (epoch, offset) state is saved in checkpoints for exact resume.
"""

import numpy as np
import torch

from ckallm.data.formats import IGNORE


class PadCollator:
    """Right-pad to the longest row (rounded up to `multiple_of`)."""

    def __init__(self, pad_id: int, multiple_of: int = 8):
        self.pad_id, self.multiple_of = pad_id, multiple_of

    def __call__(self, rows: list[dict]) -> dict:
        n = max(len(r["input_ids"]) for r in rows)
        n = -(-n // self.multiple_of) * self.multiple_of
        ids = torch.full((len(rows), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(rows), n), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for i, r in enumerate(rows):
            k = len(r["input_ids"])
            ids[i, :k] = torch.tensor(r["input_ids"])
            labels[i, :k] = torch.tensor(r["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


class MicroBatchStream:
    """Endless iterator of collated micro-batches over a dataset.

    group_by_length > 1 sorts each window of that many micro-batches by length
    before batching (less padding; order within the epoch stays seeded).
    """

    def __init__(self, dataset, micro_size: int, collate, seed: int = 0, rank: int = 0,
                 world: int = 1, group_by_length: int = 1):
        self.ds, self.micro, self.collate = dataset, micro_size, collate
        self.seed, self.rank, self.world, self.group = seed, rank, world, group_by_length
        self.epoch, self.offset = 0, 0
        self._order = None
        if self.batches_per_epoch == 0:
            raise ValueError(f"dataset of {len(dataset)} rows is smaller than one micro-batch per rank")

    @property
    def batches_per_epoch(self) -> int:
        return (len(self.ds) // self.world) // self.micro

    def _epoch_order(self) -> list[list[int]]:
        perm = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.ds))[self.rank::self.world]
        batches = [perm[i:i + self.micro] for i in range(0, self.batches_per_epoch * self.micro, self.micro)]
        if self.group > 1:
            lengths = np.asarray(self.ds["length"]) if "length" in self.ds.column_names else None
            if lengths is not None:
                flat = np.concatenate(batches)
                win = self.group * self.micro
                flat = np.concatenate([sorted(flat[i:i + win], key=lambda j: -lengths[j])
                                       for i in range(0, len(flat), win)])
                batches = [flat[i:i + self.micro] for i in range(0, len(flat), self.micro)]
        return [b.tolist() for b in batches]

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        if self._order is None:
            self._order = self._epoch_order()
        if self.offset >= len(self._order):
            self.epoch, self.offset, self._order = self.epoch + 1, 0, None
            return next(self)
        idx = self._order[self.offset]
        self.offset += 1
        cols = self.ds[idx]  # one batched Arrow read
        return self.collate([{"input_ids": a, "labels": b} for a, b in zip(cols["input_ids"], cols["labels"])])

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "offset": self.offset}

    def load_state_dict(self, state: dict) -> None:
        self.epoch, self.offset, self._order = state["epoch"], state["offset"], None
