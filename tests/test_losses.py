"""Loss math: CKA identities from docs/proposal.tex, chunked CE/KL, hidden-state losses, weighting."""

import types

import pytest
import torch
import torch.nn.functional as F

from ckallm.losses import LOSSES, linear_cka, masked_linear_cka
from ckallm.losses.base import chunked_sum, resolve_layers
from ckallm.losses.weighting import WEIGHTINGS


def gram_cka(x, y):
    """CKA written exactly as in docs/proposal.tex: centred Gram matrices, Frobenius cosine."""
    x, y = x - x.mean(0), y - y.mean(0)
    kx, ky = x @ x.T, y @ y.T
    return (kx * ky).sum() / (kx.norm() * ky.norm())


@pytest.mark.parametrize("n,d", [(20, 64), (200, 16)])   # Gram form and feature form
def test_cka_matches_plan_definition(n, d):
    torch.manual_seed(0)
    x, y = torch.randn(n, d, dtype=torch.float64), torch.randn(n, d, dtype=torch.float64)
    y = y + 0.5 * x
    assert torch.allclose(linear_cka(x, y).double(), gram_cka(x, y), atol=1e-5)


def test_one_minus_cka_is_normalised_gram_distance():
    torch.manual_seed(0)
    x, y = torch.randn(30, 8, dtype=torch.float64), torch.randn(30, 8, dtype=torch.float64)
    x, y = x - x.mean(0), y - y.mean(0)
    kx, ky = x @ x.T, y @ y.T
    dist = 0.5 * (kx / kx.norm() - ky / ky.norm()).norm() ** 2
    assert torch.allclose(1 - gram_cka(x, y), dist)


def test_cka_invariances():
    torch.manual_seed(0)
    x = torch.randn(50, 32)
    q, _ = torch.linalg.qr(torch.randn(32, 32))
    assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-5)
    assert linear_cka(x, 3.0 * x @ q + 2.0) == pytest.approx(1.0, abs=1e-4)   # rotation, scale, shift
    assert linear_cka(x, torch.randn(50, 32)) < 0.9


def test_cka_gradient_flows():
    x = torch.randn(10, 8, requires_grad=True)
    (1 - linear_cka(x, torch.randn(10, 8))).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_chunked_ce_equals_full():
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 50, bias=False)
    h = torch.randn(37, 16, requires_grad=True)
    y = torch.randint(0, 50, (37,))
    full = F.cross_entropy(head(h), y, reduction="sum")
    g_full = torch.autograd.grad(full, h)[0]
    chunked = chunked_sum(lambda a, b: F.cross_entropy(head(a), b, reduction="sum"), h, y, chunk=8)
    g_chunk = torch.autograd.grad(chunked, h)[0]
    assert torch.allclose(full, chunked, atol=1e-4) and torch.allclose(g_full, g_chunk, atol=1e-5)


def _fake_outputs(hidden, head, n_layers=3):
    return types.SimpleNamespace(last_hidden=hidden[-1], hidden_states=tuple(hidden), head=head)


def _batch(B=2, T=12):
    labels = torch.full((B, T), -100)
    labels[:, 6:] = 7
    mask = torch.ones(B, T, dtype=torch.long)
    mask[1, 10:] = 0
    labels[1, 10:] = -100
    return {"input_ids": torch.zeros(B, T, dtype=torch.long), "labels": labels, "attention_mask": mask}


@pytest.mark.parametrize("spec", [{"type": "kl"}, {"type": "kl", "direction": "reverse"},
                                  {"type": "mse"}, {"type": "mse", "normalize": "teacher_rms"},
                                  {"type": "cosine"}, {"type": "cka"}, {"type": "cka", "granularity": "batch"}])
def test_teacher_losses_vanish_when_student_equals_teacher(spec):
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 20, bias=False)
    hidden = [torch.randn(2, 12, 8) for _ in range(4)]
    out = _fake_outputs(hidden, head)
    loss = LOSSES.build(spec, num_layers=3)
    batch = _batch()
    assert float(loss(batch, out, out).detach()) == pytest.approx(0.0, abs=1e-4)
    other = _fake_outputs([h + torch.randn_like(h) for h in hidden], head)
    assert float(loss(batch, other, out).detach()) > 1e-3


def test_counts_follow_positions():
    batch = _batch()
    assert LOSSES.build({"type": "ce"}, num_layers=3).count(batch) == 6 + 4     # labelled next tokens
    assert LOSSES.build({"type": "mse", "positions": "all"}, num_layers=3).count(batch) == 12 + 10
    assert LOSSES.build({"type": "cka"}, num_layers=3).count(batch) == 2       # sequences
    assert LOSSES.build({"type": "cka", "granularity": "batch"}, num_layers=3).count(batch) == 1


def test_layer_specs():
    assert resolve_layers("all", 16) == list(range(1, 17))
    assert resolve_layers("mid", 16) == [6, 7, 8, 9, 10]
    assert resolve_layers("last", 16) == [16]
    assert resolve_layers([-1, 0, 4], 16) == [0, 4, 16]
    with pytest.raises(ValueError):
        resolve_layers([17], 16)


def test_ema_ratio_weighting_balances_magnitudes():
    losses = [types.SimpleNamespace(name="ce", weight=1.0), types.SimpleNamespace(name="cka", weight=0.5)]
    w = WEIGHTINGS.build({"type": "ema_ratio", "beta": 0.0}, losses=losses)
    assert w.weights() == {"ce": 1.0, "cka": 0.5}         # first step: fixed weights
    w.observe({"ce": 2.0, "cka": 0.01})
    weights = w.weights()
    assert weights["ce"] == 1.0
    assert weights["cka"] * 0.01 == pytest.approx(0.5 * 2.0, rel=1e-4)   # cka term = 0.5 x ce


@pytest.mark.parametrize("T,d", [(12, 32), (40, 8)])     # Gram form and feature form
def test_masked_cka_equals_per_sequence_loop(T, d):
    torch.manual_seed(0)
    x, y = torch.randn(4, T, d), torch.randn(4, T, d)
    y = y + x
    mask = torch.rand(4, T) > 0.3
    mask[0] = True
    batched = masked_linear_cka(x, y, mask)
    looped = torch.stack([linear_cka(x[b][mask[b]], y[b][mask[b]]) for b in range(4)])
    assert torch.allclose(batched, looped, atol=1e-5)


def test_cka_loss_gradient_finite_with_degenerate_rows():
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 20, bias=False)
    hidden = [torch.randn(3, 6, 8, requires_grad=True) for _ in range(4)]
    student = _fake_outputs(hidden, head)
    teacher = _fake_outputs([h.detach() + 0.1 * torch.randn_like(h) for h in hidden], head)
    batch = {"input_ids": torch.zeros(3, 6, dtype=torch.long), "labels": torch.full((3, 6), -100),
             "attention_mask": torch.tensor([[1] * 6, [1] + [0] * 5, [1] * 4 + [0] * 2])}   # row 1: one token
    loss = LOSSES.build({"type": "cka"}, num_layers=3)
    assert loss.count(batch) == 2
    out = loss(batch, student, teacher)
    out.backward()
    assert torch.isfinite(out) and all(torch.isfinite(h.grad).all() for h in hidden[1:])
