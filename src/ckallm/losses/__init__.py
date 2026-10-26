"""Pluggable training losses and loss-weighting schemes.

In a train config:

    losses:
      - {type: ce}
      - {type: cka, weight: 0.1, layers: mid, positions: all}
    weighting: {type: fixed}

Registered losses: ce, kl, mse, cosine, cka. New ones: subclass Loss in any
module imported here and decorate with @LOSSES.register("name").
"""

from ckallm.losses import lm, representation  # noqa: F401  (register built-in losses)
from ckallm.losses.base import LOSSES, Loss, resolve_layers
from ckallm.losses.representation import linear_cka, masked_linear_cka
from ckallm.losses.weighting import WEIGHTINGS


def build_losses(specs: list[dict], num_layers: int) -> list[Loss]:
    """Instantiate loss specs; names default to the type (cka, cka_2, ...)."""
    losses, seen = [], {}
    for spec in specs:
        loss = LOSSES.build(spec, num_layers=num_layers)
        if loss.name is None:
            seen[spec["type"]] = seen.get(spec["type"], 0) + 1
            n = seen[spec["type"]]
            loss.name = spec["type"] if n == 1 else f"{spec['type']}_{n}"
        losses.append(loss)
    if len({loss.name for loss in losses}) != len(losses):
        raise ValueError(f"duplicate loss names: {[loss.name for loss in losses]}")
    return losses


__all__ = ["LOSSES", "WEIGHTINGS", "Loss", "build_losses", "linear_cka", "masked_linear_cka", "resolve_layers"]
