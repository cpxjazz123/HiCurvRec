"""Issue #545 mutations: every injected defect is caught by an explicit assertion."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvdiff as CV  # noqa: E402
import curvdiff_reference as REF  # noqa: E402


def _pair(seed=0, n=32, scale=0.4):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 32)) * scale
    b = a + rng.normal(size=a.shape) * 0.1
    return a, b


def _mutant_mobius(yu, yv, c, scales):
    """Wrong cross term: the x^2/y^2 coefficients swapped."""
    total = np.zeros(len(yu))
    for k in range(4):
        sl = slice(k * 8, (k + 1) * 8)
        pu = REF.exp_map(yu[:, sl] / scales[k], c[k])
        pv = REF.exp_map(yv[:, sl] / scales[k], c[k])
        x, y = -pu, pv
        x2 = (x * x).sum(-1, keepdims=True)
        y2 = (y * y).sum(-1, keepdims=True)
        xy = (x * y).sum(-1, keepdims=True)
        num = (1 - c[k] * x2) * y + (1 + c[k] * y2) * x
        den = 1 - 2 * c[k] * xy + c[k] ** 2 * x2 * y2
        w = num / den
        nw = np.linalg.norm(w, axis=-1)
        total += (np.arctanh(np.clip(math.sqrt(abs(c[k])) * nw, None, 1 - 1e-5)) / math.sqrt(abs(c[k]))) ** 2
    return np.sqrt(total + 1e-12)


def test_mobius_cross_term_mutation():
    a, b = _pair(1)
    c = torch.tensor([-0.3, -0.3, -0.3, -0.3], dtype=torch.float64)
    scales = torch.tensor([1.0, 0.8, 1.2, 0.9], dtype=torch.float64)
    produced = CV.manifold_distance(torch.tensor(a), torch.tensor(b), c, scales).numpy()
    mutant = _mutant_mobius(a, b, np.array([-0.3] * 4), np.array([1.0, 0.8, 1.2, 0.9]))
    assert np.max(np.abs(produced - mutant)) > 1e-4
    assert np.allclose(produced, REF.manifold_distance(a, b, np.array([-0.3] * 4),
                                                       np.array([1.0, 0.8, 1.2, 0.9])),
                       rtol=1e-7, atol=1e-10)


def test_block_scale_mutation():
    a, b = _pair(2)
    scales = np.array([1.0, 0.5, 2.0, 0.75])
    produced = CV.manifold_distance(torch.tensor(a), torch.tensor(b),
                                    torch.zeros(4, dtype=torch.float64),
                                    torch.tensor(scales)).numpy()
    mutant = np.linalg.norm(a - b, axis=1)
    assert not np.allclose(produced, mutant, rtol=1e-3)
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
    # the reference agrees with the positive branch only if the sign is kept
    v = torch.tensor(np.random.default_rng(4).normal(size=(8, 8)) * 0.1)
    p = CV.exp_map(v, torch.tensor(0.4, dtype=torch.float64)).numpy()
    d_pos = REF.distance(p, np.zeros_like(p), 0.4)
    d_neg = REF.distance(p, np.zeros_like(p), -0.4)
    assert not np.allclose(d_pos, d_neg, rtol=1e-2, atol=1e-4)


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


def test_masked_row_mutation():
    rng = np.random.default_rng(7)
    Y = rng.normal(size=(12, 32))
    valid = np.array([True] * 10 + [False] * 2)
    frame = CV._eval_frame(Y, valid)
    assert np.all(frame[~valid] == 0.0)
    mutant = (Y - Y[valid].mean(0)) / Y[valid].std(0)
    assert not np.allclose(mutant[~valid], 0.0)


def _approx(value):
    import pytest
    return pytest.approx(value, rel=1e-9, abs=1e-12)
