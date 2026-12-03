"""Issue #564: frozen calibrated curvature and zero-curvature warmup tests."""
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


def test_warmup_schedule_and_calibrated_curvature():
    assert CQ.curvature_scale(0) == 0.0
    assert CQ.curvature_scale(50) == 0.5
    assert CQ.curvature_scale(100) == 1.0
    assert CQ.curvature_scale(1000) == 1.0
    assert torch.allclose(CQ.effective_curvatures(0), torch.zeros(4))
    assert torch.allclose(CQ.effective_curvatures(100),
                          torch.tensor(CQ.CALIBRATED_CURVATURES))
    assert max(abs(value) for value in CQ.CALIBRATED_CURVATURES) <= CQ.CMAX


def test_calibrated_curvature_is_frozen_and_not_a_parameter():
    model = _model(1)
    names = dict(model.named_parameters())
    assert not any("alpha" in name or "curvature" in name for name in names)
    assert not any("calibrated" in name for name in model.state_dict())


def test_zero_curvature_matches_euclidean_quantizer():
    model = _model(2)
    x = torch.randn(8, 32)
    curved = model.rq(x, curvature=True, curvature_scale=0.0)
    euclidean = model.rq(x, curvature=False)
    assert torch.equal(curved[3], euclidean[3])
    assert torch.allclose(curved[0], euclidean[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(curved[1], euclidean[1], atol=1e-6, rtol=1e-6)


def test_zero_curvature_distance_and_residual_identities():
    torch.manual_seed(3)
    r = torch.randn(6, 32, dtype=torch.float64)
    e = torch.randn(6, 32, dtype=torch.float64)
    scales = torch.tensor([0.8, 1.0, 1.1, 0.9], dtype=torch.float64)
    assert torch.allclose(CQ.curvature_point_distance(r, e, torch.zeros(4), scales),
                          (r - e).norm(dim=1), atol=1e-10, rtol=1e-10)
    assert torch.allclose(CQ.geodesic_residual(r, e, torch.zeros(4), scales), r - e,
                          atol=1e-10, rtol=1e-10)
    d = CQ.curvature_distance(r, e, torch.zeros(4), scales)
    assert torch.allclose(d.diagonal(), (r - e).norm(dim=1), atol=1e-10, rtol=1e-10)


def test_calibrated_distance_is_finite_and_symmetric_at_extremes():
    torch.manual_seed(4)
    a = torch.randn(9, 32) * 0.2
    b = torch.randn(9, 32) * 0.2
    c = torch.tensor(CQ.CALIBRATED_CURVATURES)
    scales = torch.tensor([0.8, 1.0, 1.1, 0.9])
    d = CQ.curvature_distance(a, b, c, scales)
    assert bool(torch.isfinite(d).all())
    assert bool((d >= 0).all())
    assert torch.allclose(d, CQ.curvature_distance(b, a, c, scales).t(),
                          atol=1e-5, rtol=1e-4)
