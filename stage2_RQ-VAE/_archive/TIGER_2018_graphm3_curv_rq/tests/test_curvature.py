"""Issue #505: kappa-Stereographic manifold identities and stability."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from curvature import (add_c, arctan_c, dist_c, exp0, log0, pair_scale_ratio,
                       project, tan_c)  # noqa: E402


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
    dn = dist_c(x, y, _c(-1e-7))
    dp = dist_c(x, y, _c(1e-7))
    assert torch.allclose(dn, d0, atol=1e-6) and torch.allclose(dp, d0, atol=1e-6)


def test_moebius_left_translation_is_an_isometry_and_zero_curvature_is_addition():
    torch.manual_seed(2)
    a = torch.randn(12, 4, dtype=torch.float64) * 0.05
    x = torch.randn(12, 4, dtype=torch.float64) * 0.05
    y = torch.randn(12, 4, dtype=torch.float64) * 0.05
    for value in (-0.2, 0.0, 0.2):
        c = _c(value)
        left = dist_c(add_c(a, x, c), add_c(a, y, c), c)
        right = dist_c(x, y, c)
        assert torch.allclose(left, right, atol=3e-5), value
    assert torch.allclose(add_c(x, y, _c(0.0)), x + y)


def test_safe_projection_and_extreme_inputs_stay_finite():
    huge = torch.full((4, 3), 1e6, dtype=torch.float64)
    for value in (-0.2, 0.0, 0.2):
        c = _c(value)
        p = project(huge, c)
        assert torch.isfinite(p).all()
        assert torch.isfinite(exp0(huge, c)).all()
        assert torch.isfinite(log0(huge, c)).all()
    small = torch.full((4, 3), 1e-9, dtype=torch.float64)
    assert torch.isfinite(exp0(small, _c(0.0))).all()
    assert torch.allclose(exp0(small, _c(0.0)), small, atol=1e-12)


def test_taylor_branches_are_smooth_around_zero():
    r = torch.tensor([0.1, 0.3, 1.0], dtype=torch.float64)
    for value in (-1e-7, 0.0, 1e-7):
        c = _c(value)
        assert torch.allclose(tan_c(r, c), r + value * r.pow(3) / 3.0, atol=1e-12)
        assert torch.allclose(arctan_c(r, c), r - value * r.pow(3) / 3.0, atol=1e-12)


def test_scale_ratio_is_one_at_zero_curvature():
    torch.manual_seed(3)
    x = torch.randn(32, 4, dtype=torch.float64)
    c = torch.tensor(0.0, dtype=torch.float64)
    rho = pair_scale_ratio(x, c)
    assert abs(float(rho) - 1.0) < 1e-9
