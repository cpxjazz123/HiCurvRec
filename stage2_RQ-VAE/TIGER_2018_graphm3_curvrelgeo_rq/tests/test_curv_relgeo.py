"""Issue #599: scale-invariant product-curvature relational alignment tests."""
from __future__ import annotations
import sys
from pathlib import Path
import torch
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curv_relgeo as R
import curvdiff_m3 as CD

def test_vectorized_distance_matches_pairwise_calls():
    torch.manual_seed(0)
    s = torch.randn(9, 32)
    c = torch.tensor([-0.5, 0.0, 0.4, 0.7])
    scales = torch.ones(4)
    got = R.pairwise_distance(s, c, scales)
    want = torch.empty(9, 9)
    for i in range(9):
        for j in range(9):
            want[i, j] = 0.5 * (CD.manifold_distance(s[i:i+1], s[j:j+1], c, scales)
                                 + CD.manifold_distance(s[j:j+1], s[i:i+1], c, scales))
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.allclose(got, got.T, atol=1e-7)
    assert torch.all(got >= 0) and torch.allclose(got.diagonal(), torch.zeros(9), atol=1e-7)

def test_distance_zero_curvature_is_euclidean():
    s = torch.randn(7, 32)
    c = torch.zeros(4)
    got = R.pairwise_distance(s, c)
    want = torch.cdist(s, s)
    assert torch.allclose(got, want, atol=1e-5)

def _module():
    torch.manual_seed(1)
    teacher = torch.randn(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    scales = torch.ones(4)
    return R.CurvRelGeoModule(torch.tensor([-0.4, 0.3, 0.0, 0.5]), teacher, valid, scales)

def test_scale_invariance_and_gradients():
    m = _module()
    q = torch.randn(24, 32, requires_grad=True)
    idx = torch.arange(24)
    valid = torch.ones(24, dtype=torch.bool)
    base = m(q, idx, valid)
    scaled = m(q * 0.01, idx, valid)
    assert torch.allclose(base, scaled, atol=1e-5)
    base.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert float(q.grad.abs().sum()) > 0
    assert m.raw_c.grad is not None and torch.isfinite(m.raw_c.grad).all()
    assert float(m.raw_c.grad.abs().sum()) > 0

def test_zero_curvature_and_small_mask_are_safe():
    m = _module()
    m.kappa = 0.0
    q = torch.randn(8, 32, requires_grad=True)
    loss = m(q, torch.arange(8), torch.zeros(8, dtype=torch.bool))
    assert float(loss.detach()) == 0.0
    assert torch.isfinite(loss)
