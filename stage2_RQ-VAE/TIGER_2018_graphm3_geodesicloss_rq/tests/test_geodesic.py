"""Issue #681: signed geodesic loss and c=0 baseline identity."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import geodesic
from graphcoord import graph_coordinate_loss


def test_c_zero_loss_is_bitwise_the_frozen_baseline():
    torch.manual_seed(0)
    head = torch.nn.Linear(8, 4)
    quantized = torch.randn(16, 8)
    target = torch.randn(16, 4)
    valid = torch.ones(16, dtype=torch.bool)
    c = torch.zeros((), requires_grad=True)
    old = graph_coordinate_loss(head, quantized, target, valid, weight=0.02, delta=1.0)
    new = geodesic.coordinate_loss(head, quantized, target, valid, weight=0.02, delta=1.0, c=c)
    assert torch.equal(old, new)
    new.backward()
    assert c.grad is not None and float(c.grad.abs()) > 0.0


def test_exp_log_round_trip_sphere_and_hyperbolic():
    torch.manual_seed(1)
    z = torch.randn(32, 5)
    for c in (0.3, -0.3):
        x = geodesic.exp_map(z, c)
        back = geodesic.log_map(x, c)
        assert torch.allclose(back, z, atol=1e-5, rtol=1e-4)


def test_distance_is_symmetric_nonnegative_and_triangular():
    torch.manual_seed(2)
    u, v, w = torch.randn(3, 6)
    for c in (0.25, -0.25, 0.0):
        duv = geodesic.geodesic_distance(u, v, c)
        dvu = geodesic.geodesic_distance(v, u, c)
        assert torch.allclose(duv, dvu, atol=1e-6)
        assert float(duv) >= 0.0
        duw = geodesic.geodesic_distance(u, w, c)
        dvw = geodesic.geodesic_distance(v, w, c)
        assert float(duw) <= float(duv + dvw) + 1e-5


def test_small_curvature_is_continuous_with_euclidean():
    torch.manual_seed(3)
    u, v = torch.randn(2, 5)
    euclidean = geodesic.geodesic_distance(u, v, 0.0)
    sphere = geodesic.geodesic_distance(u, v, 1e-8)
    hyperbolic = geodesic.geodesic_distance(u, v, -1e-8)
    assert torch.allclose(sphere, euclidean, atol=2e-3, rtol=2e-3)
    assert torch.allclose(hyperbolic, euclidean, atol=2e-3, rtol=2e-3)


def test_antipodal_and_boundary_are_finite():
    u = torch.zeros(1, 5)
    u[0, 0] = 2.0
    v = -u
    for c in (0.5, -0.5):
        d = geodesic.geodesic_distance(u, v, c)
        assert torch.isfinite(d).all()
        assert float(d) >= 0.0


def test_theta_gradient_is_nonzero_at_zero_and_c_moves():
    torch.manual_seed(4)
    pred, target = torch.randn(2, 5), torch.randn(2, 5)
    theta = torch.zeros((), requires_grad=True)
    c = 0.5 * torch.tanh(theta)
    loss = geodesic.geodesic_huber(pred, target, c).mean()
    loss.backward()
    assert theta.grad is not None and abs(float(theta.grad)) > 0.0
    opt = torch.optim.SGD([theta], lr=0.1)
    opt.step()
    moved = 0.5 * torch.tanh(theta.detach())
    assert float(moved) != 0.0


def test_distance_matches_embedded_sphere_reference():
    torch.manual_seed(5)
    u, v = torch.randn(2, 5)
    c = 0.3
    R = 1.0 / (c ** 0.5)
    x = geodesic.exp_map(u, c)
    y = geodesic.exp_map(v, c)
    ref = R * torch.acos(torch.clamp((x * y).sum(dim=-1) / (R * R), -1 + 1e-6, 1 - 1e-6))
    got = geodesic.geodesic_distance(u, v, c)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_distance_matches_embedded_hyperbolic_reference():
    torch.manual_seed(6)
    u, v = torch.randn(2, 5)
    c = -0.3
    R = 1.0 / ((-c) ** 0.5)
    x = geodesic.exp_map(u, c)
    y = geodesic.exp_map(v, c)
    inner = -x[..., 0] * y[..., 0] + (x[..., 1:] * y[..., 1:]).sum(dim=-1)
    ref = R * torch.acosh(torch.clamp(-inner / (R * R), min=1 + 1e-6))
    got = geodesic.geodesic_distance(u, v, c)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)


def test_hyperbolic_log_clamps_a_first_coordinate_below_one():
    c = -0.3
    x = torch.tensor([[1.0 - 1e-8, 0.1, 0.0]])
    out = geodesic.log_map(x, c)
    assert torch.isfinite(out).all()
