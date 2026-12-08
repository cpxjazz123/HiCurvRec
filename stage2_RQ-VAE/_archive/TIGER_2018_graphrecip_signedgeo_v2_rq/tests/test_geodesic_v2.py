"""Issue #715: squared-geodesic Huber, non-zero c initialisation, zero control."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import geodesic  # noqa: E402
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402


def _tensor(seed=715, rows=7, dim=32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, dim, generator=generator)


def _head(seed=715, out=32):
    torch.manual_seed(seed)
    return build_readout(8, out)


def test_c_zero_loss_and_gradients_are_bitwise_baseline():
    torch.manual_seed(715)
    head = build_readout(8, 32)
    quantized = _tensor(715, 7, 8)
    target = _tensor(716)
    valid = torch.tensor([True, True, False, True, True, False, True])
    c = torch.zeros((), requires_grad=True)
    got = geodesic.geodesic_squared_huber_loss(
        head, quantized, target, valid, c, weight=0.02, delta=1.0)
    got.sum().backward()
    got_grads = [p.grad.detach().clone() for p in head.parameters()]
    head.zero_grad(set_to_none=True)
    want = graph_coordinate_loss(
        head, quantized, target, valid, weight=0.02, delta=1.0)
    want.sum().backward()
    assert torch.equal(got.detach(), want.detach())
    for got_grad, parameter in zip(got_grads, head.parameters()):
        assert torch.equal(got_grad, parameter.grad)


def test_distance_squared_zero_value_is_euclidean_and_has_c_gradient():
    z = _tensor(717)
    x = _tensor(718)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    squared = geodesic.geodesic_distance_squared(z, x, c)
    assert torch.equal(squared, ((z - x) ** 2).sum(dim=-1))
    squared.sum().backward()
    assert c.grad is not None and float(c.grad.abs()) > 1e-8


def test_exp_log_are_inverse_for_both_signs():
    z = _tensor(719, 5, 32) * 0.2
    for value in (0.3, -0.3):
        c = torch.tensor(value, dtype=z.dtype)
        point = geodesic.exp_map(z, c)
        back = geodesic.log_map(point, c)
        assert torch.allclose(back, z, atol=1e-5)


def test_squared_distance_is_continuous_symmetric_and_finite():
    z = _tensor(720, 4, 32) * 0.2
    x = _tensor(721, 4, 32) * 0.2
    zero = geodesic.geodesic_distance_squared(z, x, torch.tensor(0.0))
    assert torch.equal(zero, ((z - x) ** 2).sum(dim=-1))
    for value in (1e-6, -1e-6):
        c = torch.tensor(value)
        got = geodesic.geodesic_distance_squared(z, x, c)
        assert torch.allclose(got, zero, atol=2e-3)
        assert torch.allclose(got, geodesic.geodesic_distance_squared(x, z, c), atol=1e-6)
        assert bool(torch.isfinite(got).all()) and bool((got >= 0).all())


def test_geodesic_triangle_inequality_on_squared_distances():
    z = _tensor(722, 3, 32) * 0.1
    x = _tensor(723, 3, 32) * 0.1
    y = _tensor(724, 3, 32) * 0.1
    for value in (0.2, -0.2):
        c = torch.tensor(value)
        d_xy = geodesic.geodesic_distance_squared(z, x, c).sqrt()
        d_yz = geodesic.geodesic_distance_squared(y, z, c).sqrt()
        d_xz = geodesic.geodesic_distance_squared(x, z, c).sqrt()
        assert bool((d_xy <= d_xz + d_yz + 1e-6).all())


def test_extreme_points_are_finite():
    z = torch.zeros(1, 32, dtype=torch.float64)
    x = torch.zeros(1, 32, dtype=torch.float64)
    x[0, 0] = 3.141592653589793 * 2.0
    for value in (0.25, -0.25):
        c = torch.tensor(value, dtype=torch.float64)
        squared = geodesic.geodesic_distance_squared(z, x, c)
        assert bool(torch.isfinite(squared).all()) and float(squared.item()) >= 0.0


def test_c_grad_at_initial_negative_curvature_is_nonzero():
    head = _head()
    quantized = _tensor(725, 7, 8)
    target = _tensor(726)
    valid = torch.ones(7, dtype=torch.bool)
    theta = torch.nn.Parameter(torch.tensor(
        geodesic.theta_from_curvature(geodesic.C_INIT, geodesic.C_MAX),
        dtype=torch.float64))
    c = geodesic.curvature_from_theta(theta, geodesic.C_MAX)
    assert float(c.detach()) < 0.0
    loss = geodesic.geodesic_squared_huber_loss(
        head, quantized, target, valid, c, weight=0.02, delta=1.0)
    loss.backward()
    assert theta.grad is not None and float(theta.grad.abs()) > 0.0


def test_curvature_moves_in_both_directions_from_nonzero_init():
    results = []
    for factor in (1.0, -1.0):
        theta = torch.nn.Parameter(torch.tensor(
            geodesic.theta_from_curvature(geodesic.C_INIT, geodesic.C_MAX),
            dtype=torch.float64))
        c = geodesic.curvature_from_theta(theta, geodesic.C_MAX)
        (factor * c).backward()
        opt = torch.optim.SGD([theta], lr=0.1)
        opt.step()
        results.append(float(geodesic.curvature_from_theta(theta).detach()))
    assert results[0] < geodesic.C_INIT and results[1] > geodesic.C_INIT


def test_loss_is_manual_squared_huber_for_negative_curvature():
    head = _head(727)
    quantized = _tensor(727, 7, 8)
    target = _tensor(728)
    valid = torch.tensor([True, True, False, True, True, False, True])
    c = torch.tensor(-0.1, dtype=torch.float64)
    got = geodesic.geodesic_squared_huber_loss(
        head, quantized, target, valid, c, weight=0.02, delta=1.0)
    prediction = head(quantized)
    squared = geodesic.geodesic_distance_squared(prediction[valid], target[valid], c)
    want = 0.02 * torch.where(squared <= 1.0, 0.5 * squared * squared,
                              squared - 0.5).mean()
    assert torch.allclose(got, want, atol=1e-10)
