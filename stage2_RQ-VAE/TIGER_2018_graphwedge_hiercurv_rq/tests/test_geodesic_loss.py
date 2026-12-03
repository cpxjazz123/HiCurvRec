"""Issue #558: block-RMS-locked same-manifold geodesic readout tests."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402


def _data(seed=0, n=8):
    torch.manual_seed(seed)
    q = torch.randn(n, 32, dtype=torch.float64, requires_grad=True) * 0.2
    target = torch.randn(n, 32, dtype=torch.float64) * 0.2
    valid = torch.ones(n, dtype=torch.bool)
    return q, target, valid


def _huber(x: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    absolute = x.abs()
    return torch.where(absolute <= delta, 0.5 * x * x, delta * (absolute - 0.5 * delta))


def test_zero_curvature_equals_projected_euclidean_huber():
    torch.manual_seed(1)
    head = torch.nn.Linear(32, 32).double()
    q, target, valid = _data(2)
    c = torch.zeros(4, dtype=torch.float64)
    s = torch.ones(4, dtype=torch.float64)
    got = CV.iso_geodesic_coordinate_loss(head, q, target, valid, c, s,
                                          weight=1.0, delta=1.0)
    projection = CV.isometric_projection(head(q), s)
    d = (projection - target).norm(dim=-1) / math.sqrt(32)
    expected = _huber(d, 1.0).mean()
    assert torch.allclose(got, expected, atol=1e-10, rtol=1e-10)


def test_projection_is_block_rms_locked():
    torch.manual_seed(2)
    values = torch.randn(16, 32, dtype=torch.float64) * 0.3
    scales = torch.tensor([0.8, 1.0, 1.1, 0.9], dtype=torch.float64)
    projected = CV.isometric_projection(values, scales)
    assert torch.allclose(CV.block_rms(projected), scales, atol=1e-10, rtol=1e-10)
    assert torch.allclose(CV.isometric_projection(values * 0.1, scales), projected,
                          atol=1e-7, rtol=1e-7)
    assert torch.allclose(CV.isometric_projection(values * 10.0, scales), projected,
                          atol=1e-7, rtol=1e-7)


def test_radial_scale_invariance_of_the_loss_is_exact():
    torch.manual_seed(3)
    head = torch.nn.Linear(32, 32).double()
    q, target, valid = _data(4)
    c = torch.tensor([-0.3, 0.0, 0.4, 0.7], dtype=torch.float64)
    s = torch.tensor([0.8, 1.0, 1.1, 0.9], dtype=torch.float64)

    class Scaled(torch.nn.Module):
        def __init__(self, base, factor):
            super().__init__()
            self.base = base
            self.factor = float(factor)

        def forward(self, values):
            return self.base(values) * self.factor

    base = CV.iso_geodesic_coordinate_loss(head, q, target, valid, c, s,
                                           weight=1.0, delta=1.0)
    for factor in (0.1, 0.5, 10.0, 100.0):
        got = CV.iso_geodesic_coordinate_loss(Scaled(head, factor), q, target, valid, c, s,
                                              weight=1.0, delta=1.0)
        assert torch.allclose(got, base, atol=1e-7, rtol=1e-7), factor


def test_loss_gradcheck_wrt_q_all_curvature_branches():
    torch.manual_seed(5)
    head = torch.nn.Linear(32, 32).double()
    _, target, valid = _data(6)
    q = torch.randn(4, 32, dtype=torch.float64, requires_grad=True) * 0.2
    for cval in (-0.4, 0.0, 0.4):
        c = torch.full((4,), cval, dtype=torch.float64)
        s = torch.ones(4, dtype=torch.float64)
        assert torch.autograd.gradcheck(
            lambda x: CV.iso_geodesic_coordinate_loss(head, x, target[:4], valid[:4], c, s,
                                                      weight=1.0, delta=1.0),
            (q,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_loss_is_finite_for_extreme_inputs():
    head = torch.nn.Linear(32, 32).double()
    q = torch.full((3, 32), 50.0, dtype=torch.float64)
    target = torch.full((3, 32), -50.0, dtype=torch.float64)
    valid = torch.ones(3, dtype=torch.bool)
    for cval in (-0.9, 0.0, 0.9):
        loss = CV.iso_geodesic_coordinate_loss(
            head, q, target, valid, torch.full((4,), cval, dtype=torch.float64),
            torch.ones(4, dtype=torch.float64))
        assert bool(torch.isfinite(loss))
