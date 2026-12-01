import torch
import torch.nn as nn

from margin import MARGIN_BASE, margin_loss, target_margin


def test_low_curvature_gets_larger_target_margin():
    c = torch.tensor([-2.0, 0.0, 2.0])
    m = target_margin(c)
    assert m[0] > m[1] > m[2]
    assert torch.allclose(m[1], torch.tensor(MARGIN_BASE))


def test_zero_weight_is_noop_and_gradient_is_finite():
    encoded = torch.randn(5, 4, requires_grad=True)
    codebook = torch.randn(8, 4)
    c = torch.randn(5)
    zero = margin_loss(encoded, codebook, c, weight=0.0)
    assert float(zero) == 0.0
    loss = margin_loss(encoded, codebook, c, weight=0.02)
    loss.backward()
    assert torch.isfinite(loss)
    assert encoded.grad is not None and torch.isfinite(encoded.grad).all()
    assert float(encoded.grad.norm()) > 0.0


def test_lower_curvature_produces_larger_penalty_for_same_margin():
    encoded = torch.zeros(2, 4)
    codebook = torch.zeros(2, 4)
    codebook[1, 0] = 0.1
    c = torch.tensor([-1.0, 1.0])
    loss = margin_loss(encoded, codebook, c, weight=1.0)
    low = torch.nn.functional.softplus(target_margin(c[0]) - 0.01)
    high = torch.nn.functional.softplus(target_margin(c[1]) - 0.01)
    assert torch.allclose(loss, 0.5 * (low + high), atol=1e-6)
    assert low > high
