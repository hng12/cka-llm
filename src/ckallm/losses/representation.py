"""Losses on intermediate representations, comparing student and teacher hidden
states at the same token positions: MSE, cosine, and linear CKA."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ckallm.losses.base import LOSSES, Loss, resolve_layers, token_mask


# Floor for ||K_x||_F^2 ||K_y||_F^2 of unit-norm inputs. Each factor is at least
# 1/rank (>= ~5e-4 for OLMo 2 hidden states) unless the input is degenerate, so
# the floor only ever guards 0/0. An additive eps (sqrt(xx*yy + eps), as before)
# biased 1 - CKA(x, x) by up to ~3e-5 on real sequences: 1-10% of the anchor's
# typical value, and a spurious gradient towards more anisotropic Grams.
GRAM_FLOOR = 1e-30


def float32(t: torch.Tensor):
    """No autocast: under bf16 autocast the Gram products and their sums would be
    rounded to bf16 (~3 significant digits), an error of ~1e-4 in 1 - CKA (measured on
    the real model with student == teacher, 2026-11-16) against typical values of
    ~2e-3. Every CKA here is computed in float32."""
    return torch.autocast(t.device.type, enabled=False)


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    with float32(x):
        return _linear_cka(x, y, eps)


def _linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Linear CKA between representations x [n, d1] and y [n, d2] of the same n tokens.

    Columns are centred across tokens. CKA = <K_x, K_y>_F / (||K_x||_F ||K_y||_F)
    with Gram matrices K = X X^T, so 1 - CKA is the normalised Gram-matching
    distance. Computed as n x n Grams when n <= d, else via the equivalent
    feature form <K_x, K_y>_F = ||X^T Y||_F^2 (cheaper for long sequences).
    CKA(x, x) = 1 exactly up to float rounding.
    """
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    # CKA is scale-invariant; unit scale keeps fp32 tame. sqrt(. + eps) is smooth at
    # zero, so degenerate inputs give finite gradients instead of 0 * inf = NaN.
    x = x / torch.sqrt(x.square().sum() + eps)
    y = y / torch.sqrt(y.square().sum() + eps)
    if x.shape[0] <= max(x.shape[1], y.shape[1]):
        kx, ky = x @ x.T, y @ y.T
        xy, xx, yy = (kx * ky).sum(), (kx * kx).sum(), (ky * ky).sum()
    else:
        xy, xx, yy = (x.T @ y).square().sum(), (x.T @ x).square().sum(), (y.T @ y).square().sum()
    return xy / torch.sqrt((xx * yy).clamp_min(GRAM_FLOOR))


def masked_linear_cka(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    with float32(x):
        return _masked_linear_cka(x, y, mask, eps)


def _masked_linear_cka(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Linear CKA for every row of a batch, over the tokens `mask` selects.

    x [B, T, d1], y [B, T, d2], mask [B, T] bool -> [B]; row b equals
    linear_cka(x[b][mask[b]], y[b][mask[b]]). Unselected tokens become zero rows
    after per-row centring, so they change no Gram or cross-covariance product.
    One batched computation instead of a Python loop over sequences.
    """
    m = mask.unsqueeze(-1).to(torch.float32)
    n = m.sum(1, keepdim=True).clamp_min(1.0)
    x, y = x.float() * m, y.float() * m
    x = (x - x.sum(1, keepdim=True) / n) * m
    y = (y - y.sum(1, keepdim=True) / n) * m
    x = x / torch.sqrt(x.square().sum((1, 2), keepdim=True) + eps)
    y = y / torch.sqrt(y.square().sum((1, 2), keepdim=True) + eps)
    if x.shape[1] <= max(x.shape[2], y.shape[2]):
        kx, ky = x @ x.transpose(1, 2), y @ y.transpose(1, 2)
        xy, xx, yy = (kx * ky).sum((1, 2)), kx.square().sum((1, 2)), ky.square().sum((1, 2))
    else:
        xt, yt = x.transpose(1, 2), y.transpose(1, 2)
        xy, xx, yy = (xt @ y).square().sum((1, 2)), (xt @ x).square().sum((1, 2)), (yt @ y).square().sum((1, 2))
    return xy / torch.sqrt((xx * yy).clamp_min(GRAM_FLOOR))


class _HiddenLoss(Loss):
    """Averaged over the selected layers (1/|S| sum over S), so the loss scale
    does not depend on how many layers are anchored. After each call,
    `layer_sums` holds the detached per-layer sums (same units as count()),
    which the trainer logs per layer."""

    needs_teacher = True
    needs_hidden = True

    def __init__(self, layers="all", positions: str = "all", **base):
        super().__init__(**base)
        self.layers = resolve_layers(layers, self.num_layers)
        self.positions = positions
        self.layer_sums = None


class _TokenwiseHiddenLoss(_HiddenLoss):
    """Mean over selected layers of a per-token distance; unit = token."""

    def count(self, batch):
        return float(token_mask(batch, self.positions).sum())

    def distance(self, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:  # [N, D] -> [N]
        raise NotImplementedError

    def __call__(self, batch, student, teacher):
        mask = token_mask(batch, self.positions)
        per_layer = torch.stack([self.distance(student.hidden_states[k][mask].float(),
                                               teacher.hidden_states[k][mask].float()) for k in self.layers])
        self.layer_sums = per_layer.detach().sum(1)
        return per_layer.mean(0).sum()


@LOSSES.register("mse")
class HiddenMSE(_TokenwiseHiddenLoss):
    """Mean squared error between hidden states.

    normalize: "none", or "teacher_rms" to divide by the teacher's mean squared
    activation per token (a relative error, comparable across layers whose
    residual-stream scale differs)."""

    def __init__(self, normalize: str = "none", **kw):
        super().__init__(**kw)
        if normalize not in ("none", "teacher_rms"):
            raise ValueError(f"normalize must be 'none' or 'teacher_rms', not {normalize!r}")
        self.normalize = normalize

    def distance(self, s, t):
        err = (s - t).square().mean(-1)
        return err / t.square().mean(-1).clamp_min(1e-6) if self.normalize == "teacher_rms" else err


@LOSSES.register("cosine")
class HiddenCosine(_TokenwiseHiddenLoss):
    """1 - cosine similarity between student and teacher hidden states."""

    def distance(self, s, t):
        return 1 - F.cosine_similarity(s, t, dim=-1)


@LOSSES.register("cka")
class CKALoss(_HiddenLoss):
    """Mean over selected layers of (1 - linear CKA) between student and teacher.

    granularity: "sequence" computes CKA across the tokens of each example and
    averages over examples (unit = sequence, as in the project plan);
    "batch" pools all selected tokens of a micro-batch (unit = micro-batch).
    max_tokens: optional cap on tokens per CKA (random subset; bounds cost).
    """

    def __init__(self, granularity: str = "sequence", max_tokens: int | None = None, **kw):
        super().__init__(**kw)
        if granularity not in ("sequence", "batch"):
            raise ValueError(f"granularity must be 'sequence' or 'batch', not {granularity!r}")
        self.granularity, self.max_tokens = granularity, max_tokens

    def _rows(self, batch) -> torch.Tensor:
        """[rows, T'] token mask: one row per sequence, or one row for the batch."""
        mask = token_mask(batch, self.positions)
        return mask.reshape(1, -1) if self.granularity == "batch" else mask

    def count(self, batch):
        return float((self._rows(batch).sum(1) >= 2).sum())

    def __call__(self, batch, student, teacher):
        mask = self._rows(batch)
        if self.max_tokens is not None:     # keep a random max_tokens of each row's tokens
            scores = torch.rand(mask.shape, device=mask.device).masked_fill(~mask, -1.0)
            k = min(self.max_tokens, mask.shape[1])
            mask = mask & (scores >= scores.topk(k, dim=1).values[:, -1:])
        valid = mask.sum(1) >= 2
        per_layer = []
        for layer in self.layers:
            hs, ht = student.hidden_states[layer], teacher.hidden_states[layer]
            if self.granularity == "batch":
                hs, ht = hs.reshape(1, -1, hs.shape[-1]), ht.reshape(1, -1, ht.shape[-1])
            if torch.is_grad_enabled() and hs.requires_grad:   # recompute in backward: no Grams kept
                cka = checkpoint(masked_linear_cka, hs, ht, mask, use_reentrant=False)
            else:
                cka = masked_linear_cka(hs, ht, mask)
            per_layer.append((1 - cka)[valid].sum())
        per_layer = torch.stack(per_layer)
        self.layer_sums = per_layer.detach()
        return per_layer.mean()
