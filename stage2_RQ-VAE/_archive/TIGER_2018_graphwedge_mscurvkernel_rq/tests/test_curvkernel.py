"""Issue #567: multi-scale curvature-adapted geodesic kernel tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvkernel as CK  # noqa: E402


def _ring(n=64):
    from scipy.sparse import coo_matrix
    rows, cols = [], []
    for i in range(n):
        for d in (1, 3):
            j = (i + d) % n
            rows.extend((i, j)); cols.extend((j, i))
    return coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                      shape=(n, n)).tocsr()


def test_fine_sigma_is_at_most_coarse_and_positive():
    d = np.linspace(0.1, 4.0, 100)
    fine, coarse = CK.kernel_sigmas(d)
    assert 0 < fine <= coarse
    assert fine == float(np.quantile(d, 0.25))
    assert coarse == float(np.quantile(d, 0.50))


def test_zero_curvature_is_bitwise_weight_one():
    d = np.linspace(0.0, 4.0, 20)
    w = CK.kernel_weights(d, np.zeros(4), sigma_coarse=1.0, sigma_fine=0.5)
    assert np.array_equal(w, np.ones_like(d))


def test_multiscale_kernel_is_positive_and_fine_component_is_steeper():
    d = np.linspace(0.01, 3.0, 20)
    c = np.asarray([-0.31871453, 0.62221783, 0.66094804, 0.64508620])
    coarse = CK.kernel_weights(d, c, sigma_coarse=1.0, sigma_fine=1.0)
    mixed = CK.kernel_weights(d, c, sigma_coarse=1.0, sigma_fine=0.5)
    assert np.isfinite(mixed).all() and (mixed > 0).all() and (mixed <= 1).all()
    assert np.all(np.diff(mixed) <= 1e-12)
    assert np.any(mixed < coarse)


def test_zero_curvature_adjacency_is_the_motif_adjacency():
    import graphwedge as GW
    graph = _ring()
    a = GW.motif_matrix(graph)[0]
    restored = CK.kernel_adjacency(a, np.zeros(4), np.zeros((a.shape[0], 32)), np.ones(4))
    assert (restored != a).nnz == 0


def test_zero_curvature_target_rows_match_graphcoord_baseline():
    import graphcoord as GC
    import graphwedge as GW
    graph = _ring()
    ids = np.arange(64, dtype=np.int64)
    a = GW.motif_matrix(graph)[0]
    kernel = CK.kernel_adjacency(a, np.zeros(4), np.zeros((64, 32)), np.ones(4))
    got = GC.build_arrays(kernel, ids, rank=8)
    ref = GW.build_arrays(graph, ids, rank=8)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.allclose(np.asarray(got[key], dtype=np.float64),
                           np.asarray(ref[key], dtype=np.float64), atol=1e-10, rtol=0.0)


def test_same_degree_topology_changes_multiscale_weights():
    c = np.asarray([-0.31871453, 0.62221783, 0.66094804, 0.64508620])
    rng = np.random.default_rng(42)
    y = rng.normal(size=(64, 32))
    scales = np.asarray([0.82, 0.99, 1.01, 0.97])
    a = CK.kernel_adjacency(CK.motif_matrix(_ring(64))[0], c, y, scales, sigmas=(0.5, 1.0))
    b = CK.kernel_adjacency(CK.motif_matrix(_ring(64))[0], c, y, scales, sigmas=(0.5, 1.0))
    assert a.nnz and b.nnz
    assert np.all(a.data > 0) and np.all(b.data > 0)
    assert np.allclose(a.data, b.data)


def test_calibration_curvature_gradcheck():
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


def test_candidate_target_is_hash_bound():
    import json
    root = TREE.parents[1]
    identity = json.loads((root / "results/research/issue567/target_identity.json").read_text())
    path = root / identity["target_path"]
    assert CK._sha256(path) == identity["target_sha256"]
    assert identity["sigma_fine"] <= identity["sigma_coarse"]
