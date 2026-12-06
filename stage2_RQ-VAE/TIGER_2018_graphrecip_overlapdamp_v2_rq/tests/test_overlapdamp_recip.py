"""Issue #727: overlap-damped curvature kernel on reciprocal dyad edges."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphrecip as GREC  # noqa: E402
import recipkernel as K  # noqa: E402
import recip_zero_diag as RZD  # noqa: E402


def _recip_graph(n=32):
    rows, cols = [], []
    for i in range(n):
        j = (i + 1) % n
        rows.extend((i, j))
        cols.extend((j, i))
    for i in range(0, n, 4):
        j = (i + 2) % n
        rows.extend((i, j))
        cols.extend((j, i))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _edges(a):
    rows = np.repeat(np.arange(a.shape[0]), np.diff(a.indptr))
    return rows, a.indices


def test_zero_curvature_is_bitwise_weight_one():
    a = GREC.motif_matrix(_recip_graph())[0].copy()
    restored = K.kernel_adjacency(a, np.zeros(4), np.zeros((a.shape[0], 32)),
                                  np.ones(4), gain=0.0)
    assert (restored != a).nnz == 0


def test_phi_zero_is_exactly_the_two_scale_kernel():
    d = np.linspace(0.0, 4.0, 101)
    beta = 0.655
    sig = (1.2551, 1.4802)
    got = K._sph_kernel(d, beta, sig, np.zeros_like(d))
    ref = 1.0 + beta * (0.5 * np.exp(-d * d / (2 * sig[1] ** 2)) +
                        0.5 * np.exp(-d * d / (2 * sig[0] ** 2)))
    assert np.max(np.abs(got - ref)) < 1e-12


def test_positive_phi_damps_strictly_to_at_least_one():
    d = np.linspace(0.01, 4.0, 101)
    beta = 0.655
    sig = (1.2551, 1.4802)
    base = K._sph_kernel(d, beta, sig, np.zeros_like(d))
    for phi in (0.0, 0.05, 0.5, 1.0):
        got = K._sph_kernel(d, beta, sig, np.full_like(d, phi))
        assert np.all(got >= 1.0)
        assert np.all(got <= base + 1e-15)
        if phi > 0:
            assert np.all(got < base)
    assert np.allclose(K._sph_kernel(d, beta, sig, np.ones_like(d)), 1.0)


def test_jaccard_clears_self_loops_and_stays_in_unit_interval():
    a = _recip_graph()
    b = a.copy()
    b.setdiag(1.0)
    b.eliminate_zeros()
    rows, cols = _edges(a)
    dirty = K._jaccard_phi(b, rows, cols)
    clean = K._jaccard_phi(a, rows, cols)
    assert np.allclose(dirty, clean)
    assert np.all(dirty >= 0) and np.all(dirty <= 1)


def test_zero_curvature_end_to_end_matches_graphrecip():
    graph = _recip_graph(64)
    ids = np.arange(64, dtype=np.int64)
    a = GREC.motif_matrix(graph)[0]
    kernel = K.kernel_adjacency(a, np.zeros(4), np.zeros((64, 32)),
                                np.ones(4), gain=0.0)
    got, diag = RZD.build_arrays(kernel, ids, rank=8)
    plain = GREC.build_arrays(graph, ids, rank=8)
    assert diag["diagonal_max_abs"] == 0.0
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(plain[key])), key


def test_positive_sph_kernel_is_bounded_and_finite():
    d = np.linspace(1e-6, 1e6, 200)
    got = K._sph_kernel(d, 0.655, (1.0, 2.0), np.zeros_like(d))
    assert np.isfinite(got).all()
    assert np.all(got >= 1.0)
    assert np.all(got <= 1.655 + 1e-12)
    hyp = K._kernel_pair(d, 0.5, (1.0, 2.0))
    assert np.isfinite(hyp).all() and np.all(hyp > 0)


def test_curvdiff_curvature_gradient_is_nonzero():
    import curvdiff as CD
    alpha = torch.tensor([0.31, -0.27, 0.77, 0.12], dtype=torch.float64,
                         requires_grad=True)
    u = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    v = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    scales = torch.tensor([0.82, 0.99, 1.01, 0.97], dtype=torch.float64)
    def scalar(a):
        return CD.manifold_distance(u, v, CD.curvature(a), scales).sum()
    assert torch.autograd.gradcheck(scalar, (alpha,), eps=1e-6,
                                    atol=1e-4, rtol=1e-3)


def test_real_graph_kernel_audit_and_identity():
    identity = K.load_identity()
    target = GREC.RecipTarget(identity["target_path"])
    assert int(target.valid.sum()) == 2052
    assert identity["kernel_active"] is True
    assert identity["beta_plus"] > 0.0 and identity["beta_minus"] == 0.0
    assert 1.0 <= identity["kernel_sph_min"] <= identity["kernel_sph_max"]
    assert identity["kernel_weight_mean"] > 1.0
    assert 0.0 <= identity["jaccard_q10"] <= identity["jaccard_q90"] <= 1.0
    assert identity["kernel_weight_all_one"] is False
    assert K._sha256(Path(identity["target_path"])) == identity["target_sha256"]


def test_calibration_is_hash_bound():
    cal = K.load_calibration()
    assert cal["curvatures"].shape == (4,)
    assert np.all(np.isfinite(cal["curvatures"]))
    assert np.all(cal["block_scales"] > 0)
    assert 0.0 <= cal["gain"] < 1.0
    assert cal["gain"] > 0.9
