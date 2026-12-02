"""Issue #507: fixed manifold identities, safe gradients and Jacobi calibration."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from curvature import (add_c, arctan_c, dist_c, exp0, geodesic_sq, jacobi_perp,
                       log0, project, s_iso_sq, safe_norm, tan_c)  # noqa: E402


def _c(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64)


def test_exp_log_are_inverse_on_every_branch():
    torch.manual_seed(0)
    v = torch.randn(24, 4, dtype=torch.float64) * 0.4
    for value in (-0.2, -1e-7, 0.0, 1e-7, 0.2):
        c = _c(value)
        back = log0(exp0(v, c), c)
        assert torch.allclose(back, v, atol=2e-5, rtol=0.0), value


def test_distance_is_symmetric_nonnegative_and_continuous_across_zero():
    torch.manual_seed(1)
    x = torch.randn(16, 4, dtype=torch.float64) * 0.1
    y = torch.randn(16, 4, dtype=torch.float64) * 0.1
    for value in (-0.2, -1e-7, 0.0, 1e-7, 0.2):
        c = _c(value)
        d = dist_c(x, y, c)
        assert torch.allclose(d, dist_c(y, x, c), atol=1e-9)
        assert bool((d >= 0).all())
    d0 = dist_c(x, y, _c(0.0))
    assert torch.allclose(d0, (x - y).norm(dim=-1), atol=1e-10)


def test_moebius_translation_is_an_isometry_and_zero_curvature_is_addition():
    torch.manual_seed(2)
    a = torch.randn(12, 4, dtype=torch.float64) * 0.05
    x = torch.randn(12, 4, dtype=torch.float64) * 0.05
    y = torch.randn(12, 4, dtype=torch.float64) * 0.05
    for value in (-0.2, 0.0, 0.2):
        c = _c(value)
        assert torch.allclose(dist_c(add_c(a, x, c), add_c(a, y, c), c),
                              dist_c(x, y, c), atol=3e-5)
    assert torch.allclose(add_c(x, y, _c(0.0)), x + y)


def test_coincident_points_have_finite_gradients():
    x = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    d = dist_c(x, x, c).sum() + geodesic_sq(x, x, c).sum()
    d.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(c.grad)


def test_safe_norm_and_projection_stay_finite():
    huge = torch.full((4, 3), 1e6, dtype=torch.float64)
    for value in (-0.2, 0.0, 0.2):
        c = _c(value)
        assert torch.isfinite(project(huge, c)).all()
        assert torch.isfinite(exp0(huge, c)).all()
        assert torch.isfinite(log0(huge, c)).all()
    zero = torch.zeros(4, 3, dtype=torch.float64)
    assert float(safe_norm(zero).max()) <= 1e-11


def test_jacobi_factor_is_one_at_zero_curvature_and_in_taylor_band():
    r = torch.tensor([0.01, 0.2, 1.0], dtype=torch.float64)
    assert torch.allclose(jacobi_perp(r, _c(0.0)), torch.ones_like(r), atol=1e-12)
    for value in (-1e-7, 1e-7):
        c = _c(value)
        expected = 1.0 - (2.0 / 3.0) * value * r.pow(2) + (2.0 / 15.0) * value * value * r.pow(4)
        assert torch.allclose(jacobi_perp(r, c), expected, atol=1e-12)
    assert torch.allclose(s_iso_sq(r, _c(0.0), 32), torch.ones_like(r), atol=1e-12)


def test_jacobi_cancels_the_local_contraction_to_first_order():
    torch.manual_seed(3)
    dim = 32
    radius = torch.tensor([0.05, 0.1, 0.2], dtype=torch.float64)
    angle = torch.tensor(0.3, dtype=torch.float64)
    c = _c(0.01)
    x = torch.zeros(3, dim, dtype=torch.float64)
    x[:, 0] = radius
    y = torch.zeros_like(x)
    y[:, 0] = radius * torch.cos(angle)
    y[:, 1] = radius * torch.sin(angle)
    ratio = (dist_c(x, y, c) / dist_c(x, y, _c(0.0))).pow(2) / s_iso_sq(radius, c, dim)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=2e-3)
