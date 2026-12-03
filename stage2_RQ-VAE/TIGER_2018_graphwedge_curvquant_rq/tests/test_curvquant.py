"""Issue #562: zero-curvature equivalence and curvature-gradient tests."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvquant as CQ  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _model(seed=0):
    torch.manual_seed(seed)
    return RQVAE(_cfg(), in_dim=8)


def test_zero_curvature_is_strictly_euclidean_distance_and_residual():
    torch.manual_seed(1)
    r = torch.randn(6, 32, dtype=torch.float64)
    e = torch.randn(6, 32, dtype=torch.float64)
    scales = torch.tensor([0.8, 1.0, 1.1, 0.9], dtype=torch.float64)
    alpha = torch.zeros(4, dtype=torch.float64)
    got = CQ.curvature_distance(r, e, alpha, scales).diagonal()
    expected = torch.sqrt(((r - e) ** 2).reshape(6, 4, 8).sum(dim=2).sum(dim=1))
    assert torch.allclose(got, expected, atol=1e-10, rtol=1e-10)
    assert torch.allclose(CQ.geodesic_residual(r, e, alpha, scales), r - e,
                          atol=1e-10, rtol=1e-10)
    assert torch.equal(CQ.curvatures(alpha), alpha)


def test_curvature_quantizer_matches_the_euclidean_path_at_alpha_zero():
    model = _model(2)
    x = torch.randn(8, 32)
    curved = model.rq(x, curvature=True)
    euclidean = model.rq(x, curvature=False)
    assert torch.equal(curved[3], euclidean[3])
    assert torch.allclose(curved[0], euclidean[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(curved[1], euclidean[1], atol=1e-6, rtol=1e-6)


def test_curvature_parameters_receive_finite_nonzero_gradient():
    torch.manual_seed(3)
    r = torch.randn(12, 32) * 0.2
    e = torch.randn(12, 32) * 0.2
    alpha = torch.tensor([0.1, -0.1, 0.05, -0.05], dtype=torch.float64, requires_grad=True)
    scales = torch.tensor([0.8, 1.0, 1.1, 0.9], dtype=torch.float64)
    loss = CQ.geodesic_quant_loss(r.double(), e.double(), alpha, scales, beta=0.25)
    loss.backward()
    assert alpha.grad is not None and torch.isfinite(alpha.grad).all()
    assert float(alpha.grad.abs().sum()) > 0.0


def test_curvature_distance_geometry_and_extremes():
    torch.manual_seed(4)
    a = torch.randn(9, 32) * 0.2
    b = torch.randn(9, 32) * 0.2
    alpha = torch.tensor([-2.0, 0.0, 1.0, 2.0])
    scales = torch.tensor([0.8, 1.0, 1.1, 0.9])
    d = CQ.curvature_distance(a, b, alpha, scales)
    assert bool((d >= 0).all())
    assert torch.allclose(d, CQ.curvature_distance(b, a, alpha, scales).t(),
                          atol=1e-6, rtol=1e-5)
    assert bool(torch.isfinite(d).all())
    assert bool((torch.abs(CQ.curvatures(alpha)) <= CQ.CMAX).all())


def test_curvature_parameter_is_registered_in_the_model():
    model = _model(5)
    names = dict(model.named_parameters())
    assert "rq.alpha" in names
    assert names["rq.alpha"].numel() == 4
    assert torch.allclose(names["rq.alpha"].detach(), torch.zeros(4))
