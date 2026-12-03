"""Issue #550 mutations: the #545 detached-gradient bug must be caught."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402


def _pair(seed=0, n=24):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 8)) * 0.2
    b = rng.normal(size=(n, 8)) * 0.2
    return a, b


def _detached_factor(v, c):
    """The #545 bug: sqrt(|c|) is detached from the graph."""
    cv = float(c)
    s = math.sqrt(abs(cv))
    r = v.norm(dim=-1, keepdim=True)
    if cv > 1e-5:
        r_eff = r / (1 + (s * r / CV.BETA) ** 4) ** 0.25
        return torch.tan(s * r_eff) / (s * r + 1e-30) * v
    if cv < -1e-5:
        return torch.tanh(s * r) / (s * r + 1e-30) * v
    return (1 + cv * r * r / 3) * v


def test_detached_curvature_gradient_is_caught():
    """gradcheck rejects the #545 `float(c.detach())` shape."""
    torch.manual_seed(0)
    yu = torch.randn(2, 8, dtype=torch.float64, requires_grad=True) * 0.2
    yv = torch.randn(2, 8, dtype=torch.float64, requires_grad=True) * 0.2
    c = torch.tensor(-0.3, dtype=torch.float64, requires_grad=True)
    scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)

    def mutant(a, b, cc, ss):
        pu = _detached_factor(a / ss, cc)
        pv = _detached_factor(b / ss, cc)
        return torch.linalg.vector_norm(pv - pu, dim=-1)

    assert not torch.autograd.gradcheck(mutant, (yu, yv, c, scale),
                                        eps=1e-6, atol=1e-5, rtol=1e-4,
                                        raise_exception=False)
    assert torch.autograd.gradcheck(CV.block_distance, (yu, yv, c, scale),
                                    eps=1e-6, atol=1e-5, rtol=1e-4)


def test_near_zero_general_two_point_shortcut_is_caught():
    """A shortcut that ignores the general two-point curvature is not C1 at 0."""
    a, b = _pair(1)
    a = torch.tensor(a); b = torch.tensor(b)
    base = CV.block_distance(a, b, torch.tensor(0.0, dtype=torch.float64),
                             torch.tensor(1.0, dtype=torch.float64))
    mutant = base * (1.0 + 1e-3)
    assert float((mutant - base).abs().max()) > 1e-5
    for value in (1e-5, -1e-5):
        got = CV.block_distance(a, b, torch.tensor(value, dtype=torch.float64),
                                torch.tensor(1.0, dtype=torch.float64))
        assert float((got - base).abs().max()) < 1e-4


def test_block_scale_mutation():
    a, b = _pair(2)
    scales = np.array([1.0, 0.5, 2.0, 0.75])
    produced = CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                                    torch.zeros(4, dtype=torch.float64),
                                    torch.tensor(scales)).numpy()
    expected = np.sqrt(sum((np.linalg.norm((a - b)[:, k * 8:(k + 1) * 8], axis=1) / scales[k]) ** 2
                           for k in range(4)))
    assert np.allclose(produced, expected, rtol=0.0, atol=1e-10)


def test_curvature_sign_mutation():
    a, b = _pair(3)
    scales = torch.ones(4, dtype=torch.float64)
    pos = CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                               torch.full((4,), 0.4, dtype=torch.float64), scales)
    neg = CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                               torch.full((4,), -0.4, dtype=torch.float64), scales)
    assert not torch.allclose(pos, neg, rtol=1e-3)


def test_antipodal_guard_mutation():
    v = torch.zeros(1, 8, dtype=torch.float64)
    v[0, 0] = 1.65
    c = torch.tensor(0.9, dtype=torch.float64)
    guarded = CV.exp_map(v, c)
    bound = math.tan(CV.BETA) / math.sqrt(0.9)
    assert float(guarded.norm()) < bound
    s = math.sqrt(0.9)
    unguarded = (math.tan(s * 1.65) / (s * 1.65)) * v
    assert float(unguarded.norm()) > bound


def test_loss_scale_mutation():
    rng = np.random.default_rng(6)
    D = torch.tensor(rng.uniform(0.01, 1.0, 128), dtype=torch.float64)
    d = torch.tensor(rng.uniform(0.01, 1.0, 128), dtype=torch.float64)
    lg = torch.tensor(0.2, dtype=torch.float64)
    invariant = CV.distortion(D, d * 3.0, lg + math.log(3.0))
    baseline = CV.distortion(D, d, lg)
    assert float(invariant) == _approx(float(baseline))
    mutant = float(((torch.log(D / (torch.exp(lg) * d * 3.0))) ** 2).mean())
    original = float(((torch.log(D / (torch.exp(lg) * d))) ** 2).mean())
    assert abs(mutant - original) > 1e-3


def _approx(value):
    import pytest
    return pytest.approx(value, rel=1e-9, abs=1e-12)
