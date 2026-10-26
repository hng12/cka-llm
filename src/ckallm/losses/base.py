"""The loss interface and helpers shared by all losses.

A loss sees one micro-batch and the student's (and teacher's) ModelOutput:
  * __call__ returns the SUM of its per-unit values (units = tokens or
    sequences, depending on the loss);
  * count(batch) returns how many units the micro-batch contributes.
The trainer divides each loss by its total count over the whole optimizer step,
so every loss is an exact per-step mean, however the step is split into
micro-batches or padded. Add a loss with @LOSSES.register("name").

Positions (which tokens a loss looks at):
  "labels"  tokens with a training label (assistant turns in chat data)
  "all"     every non-padding token
  "prompt"  non-padding tokens without a label

Layers index the model's hidden states: 0 = token embeddings, k = output of
block k, L = final (normed) output. Specs: "all" (1..L), "mid" (middle third
of the blocks), "last", or a list of ints (negative counts from L).
"""

import torch
from torch.utils.checkpoint import checkpoint

from ckallm.data.formats import IGNORE
from ckallm.registry import Registry

LOSSES = Registry("loss")


class Loss:
    needs_teacher = False   # the trainer runs the teacher on this loss's batches
    needs_hidden = False    # intermediate hidden states, not just the last one

    def __init__(self, weight: float = 1.0, stream: str = "train", name: str | None = None, *,
                 num_layers: int):
        self.weight, self.stream, self.name, self.num_layers = float(weight), stream, name, num_layers

    def count(self, batch: dict) -> float:
        raise NotImplementedError

    def __call__(self, batch: dict, student, teacher) -> torch.Tensor:
        raise NotImplementedError


# --- positions -----------------------------------------------------------------

def next_token_mask(batch: dict, positions: str = "labels") -> torch.Tensor:
    """[B, T-1] mask of positions t whose prediction of token t+1 is scored."""
    if positions == "labels":
        return batch["labels"][:, 1:] != IGNORE
    if positions == "all":
        return batch["attention_mask"][:, 1:].bool()
    raise ValueError(f"next-token positions must be 'labels' or 'all', not {positions!r}")


def token_mask(batch: dict, positions: str = "all") -> torch.Tensor:
    """[B, T] mask of tokens a representation loss compares."""
    attn = batch["attention_mask"].bool()
    has_label = batch["labels"] != IGNORE
    masks = {"all": attn, "labels": has_label & attn, "prompt": attn & ~has_label}
    if positions not in masks:
        raise ValueError(f"positions must be one of {sorted(masks)}, not {positions!r}")
    return masks[positions]


# --- layers --------------------------------------------------------------------

def resolve_layers(spec, num_layers: int) -> list[int]:
    L = num_layers
    if spec == "all":
        return list(range(1, L + 1))
    if spec == "mid":
        return list(range(L // 3 + 1, 2 * L // 3 + 1))
    if spec == "last":
        return [L]
    layers = [i if i >= 0 else L + 1 + i for i in ([spec] if isinstance(spec, int) else spec)]
    if not all(0 <= i <= L for i in layers):
        raise ValueError(f"layer indices must be in [0, {L}], got {spec}")
    return sorted(set(layers))


# --- memory-friendly LM head ---------------------------------------------------

def chunked_sum(fn, *tensors: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """sum(fn(*chunk_i)) over row chunks; when training, each chunk is recomputed
    in backward, so [rows, vocab] logits are never all held in memory."""
    n = tensors[0].shape[0]
    total = tensors[0].new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk):
        parts = [t[i:i + chunk] for t in tensors]
        if torch.is_grad_enabled() and any(t.requires_grad for t in parts):
            total = total + checkpoint(fn, *parts, use_reentrant=False)
        else:
            total = total + fn(*parts)
    return total
