"""Losses on next-token distributions: cross-entropy (SFT) and KL to a teacher."""

import torch
import torch.nn.functional as F

from ckallm.losses.base import LOSSES, Loss, chunked_sum, next_token_mask


@LOSSES.register("ce")
class CrossEntropy(Loss):
    """Next-token cross-entropy, averaged over labelled tokens (plain SFT)."""

    def __init__(self, chunk: int = 2048, **base):
        super().__init__(**base)
        self.chunk = chunk

    def count(self, batch):
        return float(next_token_mask(batch).sum())

    def __call__(self, batch, student, teacher):
        mask = next_token_mask(batch)
        hidden = student.last_hidden[:, :-1][mask]
        targets = batch["labels"][:, 1:][mask]
        head = student.head

        def ce(h, y):
            return F.cross_entropy(head(h).float(), y, reduction="sum")

        return chunked_sum(ce, hidden, targets, chunk=self.chunk)


@LOSSES.register("kl")
class KLToTeacher(Loss):
    """Token-level KL between teacher and student next-token distributions.

    direction: "forward" = KL(teacher || student) (standard distillation),
               "reverse" = KL(student || teacher).
    Scaled by temperature**2 so gradients are comparable across temperatures.
    """

    needs_teacher = True

    def __init__(self, positions: str = "labels", temperature: float = 1.0, direction: str = "forward",
                 chunk: int = 2048, **base):
        super().__init__(**base)
        if direction not in ("forward", "reverse"):
            raise ValueError(f"direction must be 'forward' or 'reverse', not {direction!r}")
        self.positions, self.tau, self.direction, self.chunk = positions, temperature, direction, chunk

    def count(self, batch):
        return float(next_token_mask(batch, self.positions).sum())

    def __call__(self, batch, student, teacher):
        mask = next_token_mask(batch, self.positions)
        hs, ht = student.last_hidden[:, :-1][mask], teacher.last_hidden[:, :-1][mask]
        s_head, t_head, tau = student.head, teacher.head, self.tau

        def kl(h_s, h_t):
            log_q = F.log_softmax(s_head(h_s).float() / tau, dim=-1)
            with torch.no_grad():
                log_p = F.log_softmax(t_head(h_t).float() / tau, dim=-1)
            if self.direction == "forward":   # sum p (log p - log q)
                out = F.kl_div(log_q, log_p, log_target=True, reduction="sum")
            else:                             # sum q (log q - log p)
                out = F.kl_div(log_p, log_q, log_target=True, reduction="sum")
            return out * tau ** 2

        return chunked_sum(kl, hs, ht, chunk=self.chunk)
