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


def test_calibration_curvature_gradient_is_nonzero():
    import curvdiff as CD
    torch.manual_seed(5)
    alpha = torch.tensor([0.31, -0.27, 0.77, 0.12], dtype=torch.float64,
                         requires_grad=True)
    u = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    v = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    scales = torch.tensor([0.82, 0.99, 1.01, 0.97], dtype=torch.float64)

    def scalar(a):
        return CD.manifold_distance(u, v, CD.curvature(a), scales).sum()

    assert torch.autograd.gradcheck(scalar, (alpha,), eps=1e-6,
                                    atol=1e-4, rtol=1e-3)


def test_curvature_mutation_changes_distance():
    torch.manual_seed(6)
    u = torch.randn(4, 32, dtype=torch.float64) * 0.2
    v = torch.randn(4, 32, dtype=torch.float64) * 0.2
    scales = torch.ones(4, dtype=torch.float64)
    base = CQ.curvature_distance(u, v, torch.tensor(CQ.CALIBRATED_CURVATURES),
                                 scales)
    mutated = list(CQ.CALIBRATED_CURVATURES)
    mutated[1] += 0.2
    changed = CQ.curvature_distance(u, v, torch.tensor(mutated), scales)
    assert not torch.allclose(base, changed)


def _three_regular(n, jump):
    import numpy as np
    from scipy.sparse import coo_matrix
    rows, cols = [], []
    for i in range(n):
        for d in (1, jump):
            j = (i + d) % n
            rows.extend((i, j))
            cols.extend((j, i))
    return coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(n, n)).tocsr()


def test_same_degree_topology_changes_calibrated_curvature():
    import numpy as np
    import curvdiff as CD
    n = 40
    ids = np.arange(n, dtype=np.int64)
    a = _three_regular(n, 5)
    b = _three_regular(n, 7)
    fa = CD.build_arrays(a, ids, steps=24, pairs=120, device="cpu")
    fb = CD.build_arrays(b, ids, steps=24, pairs=120, device="cpu")
    assert np.isfinite(fa["curvatures"]).all()
    assert np.isfinite(fb["curvatures"]).all()
    assert not np.allclose(fa["curvatures"], fb["curvatures"], atol=1e-6, rtol=1e-5)
