"""Per-loss gradient norms on a named parameter subset.

Used by the trainer's `diagnostics.grad_norms_every` (logged during training)
and by scripts/calibrate_lambda.py, which sets each regulariser's reference
weight from them:

    lambda_ref = median over training batches of ||grad L_CE|| / ||grad L_reg||

on the same parameter subset for every method (default: all transformer
blocks; embeddings, final norm and LM head excluded, since a hidden-state
regulariser reaches some of them only partly).

Norms are of the full optimizer-step gradient (all micro-batches of the step,
each loss normalised exactly as in training), not of one micro-batch.
"""

import re

import torch

PARAM_SUBSETS = {
    "blocks": r"(^|\.)layers\.\d+\.",   # every transformer block (decoder layer)
    "all": r".*",
}


def subset_params(model, subset: str = "blocks", layers=None) -> list[tuple[str, torch.nn.Parameter]]:
    """Trainable parameters in a subset. `layers` (block indices, 0-based)
    restricts "blocks" further, e.g. to the blocks feeding anchored layers."""
    pattern = re.compile(PARAM_SUBSETS.get(subset, subset))
    out = []
    for name, p in model.named_parameters():
        if not p.requires_grad or not pattern.search(name):
            continue
        if layers is not None:
            m = re.search(r"layers\.(\d+)\.", name)
            if m is None or int(m.group(1)) not in layers:
                continue
        out.append((name, p))
    if not out:
        raise ValueError(f"no trainable parameters match subset {subset!r} (layers={layers})")
    return out


class GradAccumulator:
    """Sum of d(loss_i)/d(params) over the micro-batches of one step, per loss."""

    def __init__(self, params: list[torch.nn.Parameter], names: list[str]):
        self.params = params
        self.grads = {n: [torch.zeros_like(p, dtype=torch.float32) for p in params] for n in names}

    def add(self, name: str, value: torch.Tensor, retain_graph: bool) -> None:
        grads = torch.autograd.grad(value, self.params, retain_graph=retain_graph, allow_unused=True)
        for acc, g in zip(self.grads[name], grads):
            if g is not None:
                acc.add_(g.float())

    def norms(self) -> dict[str, float]:
        return {n: float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gs])))
                for n, gs in self.grads.items()}

    def cosine(self, a: str, b: str) -> float:
        dot = sum(float((x * y).sum()) for x, y in zip(self.grads[a], self.grads[b]))
        na, nb = self.norms()[a], self.norms()[b]
        return dot / max(na * nb, 1e-30)
