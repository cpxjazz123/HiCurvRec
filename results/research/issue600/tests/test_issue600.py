from __future__ import annotations
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"))
sys.path.insert(0, str(ROOT / "results/research/issue600"))
import curvdiff_ffl as C

def test_zero_curvature_is_euclidean_and_finite():
    torch.manual_seed(0)
    y = torch.randn(8, 32, dtype=torch.float64, requires_grad=True)
    c = torch.zeros(4, dtype=torch.float64)
    scales = torch.ones(4, dtype=torch.float64)
    d = C.manifold_distance(y[:4], y[4:], c, scales)
    want = torch.sqrt(((y[:4] - y[4:]) ** 2).sum(1) + 1e-12)
    assert torch.allclose(d, want, atol=1e-6)
    assert torch.isfinite(d).all()

def test_mixed_curvature_distance_has_gradients():
    torch.manual_seed(1)
    y = torch.randn(6, 32, dtype=torch.float64, requires_grad=True)
    c = torch.tensor([-0.5, 0.0, 0.4, 0.7], dtype=torch.float64)
    d = C.manifold_distance(y[:3], y[3:], c, torch.ones(4, dtype=torch.float64))
    assert torch.isfinite(d).all() and torch.all(d >= 0)
    d.sum().backward()
    assert y.grad is not None and torch.isfinite(y.grad).all()
    assert float(y.grad.abs().sum()) > 0

def test_ffl_and_recip_imports_are_distinct_motifs():
    sys.path.insert(0, str(ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphrecip_rq"))
    import curvdiff_recip as R
    assert C.BLOCKS == R.BLOCKS == 4 and C.STEPS == R.STEPS == 3000 and C.PAIRS == R.PAIRS == 131072
    assert C.GM4.__name__ == "graphffl" and R.GM4.__name__ == "graphrecip"
