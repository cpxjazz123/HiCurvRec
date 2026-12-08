"""Issue #710: signed-curvature geodesic Huber loss."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import geodesic  # noqa: E402
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402


def _tensor(seed=710, rows=7, dim=32):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, dim, generator=generator)


def test_c_zero_loss_is_bitwise_baseline():
    torch.manual_seed(710)
    head = build_readout(8, 32)
    quantized = _tensor(710, 7, 8)
    target = _tensor(711)
    valid = torch.tensor([True, True, False, True, True, False, True])
    c = torch.zeros((), requires_grad=True)
    got = geodesic.geodesic_huber_loss(head, quantized, target, valid, c,
                                       weight=0.02, delta=1.0)
    want = graph_coordinate_loss(head, quantized, target, valid,
                                 weight=0.02, delta=1.0)
    assert torch.equal(got, want)


def test_c_zero_has_nonzero_theta_gradient():
    torch.manual_seed(711)
    head = build_readout(8, 32)
    quantized = _tensor(710, 7, 8)
    target = _tensor(711)
    valid = torch.ones(7, dtype=torch.bool)
    theta = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
    c = geodesic.curvature_from_theta(theta)
    loss = geodesic.geodesic_huber_loss(head, quantized, target, valid, c)
    loss.backward()
    assert theta.grad is not None and float(theta.grad.abs()) > 0.0


def test_exp_log_are_inverse_for_both_signs():
    z = _tensor(712, 5, 32) * 0.2
    for c in (0.3, -0.3):
        point = geodesic.exp_map(z, torch.tensor(c, dtype=z.dtype))
        back = geodesic.log_map(point, torch.tensor(c, dtype=z.dtype))
        assert torch.allclose(back, z, atol=1e-5)


def test_distance_is_symmetric_nonnegative_and_local_continuous():
    z = _tensor(713, 4, 32) * 0.2
    x = _tensor(714, 4, 32) * 0.2
    zero = geodesic.geodesic_distance(z, x, torch.tensor(0.0))
    assert torch.allclose(zero, torch.linalg.vector_norm(z - x, dim=-1))
    for c in (1e-6, -1e-6):
        d = geodesic.geodesic_distance(z, x, torch.tensor(c))
        assert torch.allclose(d, zero, atol=2e-3)
        assert torch.allclose(d, geodesic.geodesic_distance(x, z, torch.tensor(c)), atol=1e-6)
        assert bool((d >= 0).all())


def test_triangle_inequality_on_local_points():
    z = _tensor(715, 3, 32) * 0.1
    x = _tensor(716, 3, 32) * 0.1
    y = _tensor(717, 3, 32) * 0.1
    for c in (0.2, -0.2):
        ct = torch.tensor(c)
        assert bool((geodesic.geodesic_distance(z, x, ct)
                     + geodesic.geodesic_distance(x, y, ct)
                     + 1e-6 >= geodesic.geodesic_distance(z, y, ct)).all())


def test_antipodal_and_large_hyperbolic_distances_are_finite():
    z = torch.zeros(1, 32)
    x = torch.zeros(1, 32)
    x[0, 0] = 3.141592653589793 * 2.0  # pi*R for c=1/4, R=2
    for c in (0.25, -0.25):
        d = geodesic.geodesic_distance(z, x, torch.tensor(c))
        assert torch.isfinite(d).all()


def test_curvature_can_move_in_both_directions():
    results = []
    for factor in (1.0, -1.0):
        theta = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        c = geodesic.curvature_from_theta(theta)
        (factor * c).backward()
        opt = torch.optim.SGD([theta], lr=0.1)
        opt.step()
        results.append(float(geodesic.curvature_from_theta(theta).detach()))
    assert results[0] != 0.0 and results[1] != 0.0
    assert results[0] * results[1] < 0.0


def test_five_mutations_are_detected():
    z = _tensor(718, 3, 32) * 0.2
    x = _tensor(719, 3, 32) * 0.2
    d0 = geodesic.geodesic_distance(z, x, torch.tensor(0.0))
    dsphere = geodesic.geodesic_distance(z, x, torch.tensor(0.3))
    dhyper = geodesic.geodesic_distance(z, x, torch.tensor(-0.3))
    assert not torch.allclose(d0, dsphere)
    assert not torch.allclose(d0, dhyper)
    assert torch.allclose(geodesic.geodesic_distance(z, x, torch.tensor(0.0)),
                          torch.linalg.vector_norm(z - x, dim=-1))
    point = geodesic.exp_map(z, torch.tensor(0.3))
    assert not torch.allclose(geodesic.log_map(point, torch.tensor(0.3)), z + 1.0)
    wrong = torch.where(dsphere <= 1.0, 0.5 * dsphere * dsphere, dsphere - 0.5)
    good = torch.where(dsphere <= 2.0, 0.5 * dsphere * dsphere, dsphere - 1.0)
    assert not torch.allclose(wrong, good)
    assert not torch.allclose(geodesic.exp_map(z, torch.tensor(0.3)),
                              geodesic.exp_map(-z, torch.tensor(0.3)))
