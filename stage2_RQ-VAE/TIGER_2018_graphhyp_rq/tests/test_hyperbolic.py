import math

import torch
import torch.nn as nn

from graphcoord import (BALL_RADIUS, expmap0, graph_coordinate_loss, poincare_distance,
                        poincare_scale, radius_clamp_fraction)


def test_expmap_zero_and_known_norm():
    scale = 0.5
    mapped = expmap0(torch.tensor([[1.0, 0.0], [0.0, 0.0]]), scale)
    assert torch.allclose(mapped[0], torch.tensor([math.tanh(scale), 0.0]), atol=1e-7)
    assert torch.equal(mapped[1], torch.zeros(2))


def test_boundary_is_clamped_and_counted():
    values = torch.tensor([[100.0, 0.0], [0.1, 0.0]])
    mapped = expmap0(values, 1.0)
    assert float(mapped[0].norm()) <= BALL_RADIUS + 1e-7
    assert radius_clamp_fraction(values, 1.0) == 0.5


def test_poincare_distance_known_value_and_coincidence():
    left = torch.tensor([[0.5, 0.0]])
    right = torch.tensor([[-0.2, 0.0]])
    expected = 2.0 * math.atanh(0.7 / 1.1)
    assert abs(float(poincare_distance(left, right)) - expected) < 1e-6
    assert float(poincare_distance(left, left)) < 1e-9


def test_scale_uses_median_valid_norm():
    target = torch.tensor([[3.0, 0.0], [5.0, 0.0], [100.0, 0.0]])
    valid = torch.tensor([True, True, False])
    assert abs(poincare_scale(target, valid) - math.atanh(0.5) / 4.0) < 1e-7


def test_zero_weight_and_isolated_rows_are_public_path_equivalents():
    head = nn.Linear(4, 2, bias=False)
    quantized = torch.randn(6, 4, requires_grad=True)
    target = torch.randn(6, 2)
    valid = torch.tensor([True, False, True, False, True, False])
    zero = graph_coordinate_loss(head, quantized, target, valid, weight=0.0)
    assert float(zero) == 0.0
    loss = graph_coordinate_loss(head, quantized, target, valid, weight=1.0, scale=0.5)
    assert torch.isfinite(loss)
    isolated = target.clone()
    isolated[~valid] = float("nan")
    again = graph_coordinate_loss(head, quantized, isolated, valid, weight=1.0, scale=0.5)
    assert torch.equal(loss, again)


def test_gradient_reaches_head_and_quantized():
    head = nn.Linear(4, 2, bias=True)
    quantized = torch.randn(5, 4, requires_grad=True)
    target = torch.randn(5, 2)
    valid = torch.ones(5, dtype=torch.bool)
    loss = graph_coordinate_loss(head, quantized, target, valid, weight=1.0, scale=0.5)
    loss.backward()
    assert quantized.grad is not None and torch.isfinite(quantized.grad).all()
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert float(quantized.grad.norm()) > 0.0


def test_target_perturbation_changes_frozen_target_response():
    head = nn.Linear(4, 2, bias=False)
    quantized = torch.randn(3, 4)
    target = torch.randn(3, 2)
    valid = torch.ones(3, dtype=torch.bool)
    base = graph_coordinate_loss(head, quantized, target, valid, weight=1.0, scale=0.5)
    moved = target.clone(); moved[0] += 1.0
    shifted = graph_coordinate_loss(head, quantized, moved, valid, weight=1.0, scale=0.5)
    assert not torch.equal(shifted, base)


def test_readout_state_dict_reloads_exactly():
    head = nn.Linear(4, 2, bias=True)
    clone = nn.Linear(4, 2, bias=True)
    clone.load_state_dict(head.state_dict())
    x = torch.randn(3, 4)
    assert torch.equal(head(x), clone(x))
