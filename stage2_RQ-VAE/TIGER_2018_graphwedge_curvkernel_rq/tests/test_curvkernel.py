"""Issue #565: curvature-adapted geodesic kernel tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvkernel as CK  # noqa: E402


def _ring(n=40):
    from scipy.sparse import coo_matrix
    rows, cols = [], []
    for i in range(n):
        for d in (1, 3):
            j = (i + d) % n
            rows.extend((i, j))
            cols.extend((j, i))
    return coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)),
                      shape=(n, n)).tocsr()


def test_zero_curvature_is_bitwise_weight_one():
    c = np.zeros(4, dtype=np.float32)
    d = np.linspace(0.0, 4.0, 20)
    w = CK.kernel_weights(d, c, sigma=1.0)
    assert np.array_equal(w, np.ones_like(d))


def test_kernel_weights_are_positive_and_curvature_sensitive():
    d = np.linspace(0.0, 3.0, 20)
    c = np.asarray([-0.31871453, 0.62221783, 0.66094804, 0.64508620])
    w = CK.kernel_weights(d, c, sigma=1.0)
    assert np.isfinite(w).all() and (w > 0).all() and (w <= 1).all()
    assert not np.allclose(w, 1.0)
    assert np.all(np.diff(w) <= 1e-12)


def test_zero_curvature_adjacency_is_the_motif_adjacency():
    import graphwedge as GW
    graph = _ring()
    a = GW.motif_matrix(graph)[0]
    restored = CK.kernel_adjacency(a, np.zeros(4), np.zeros((a.shape[0], 32)), np.ones(4))
    assert (restored != a).nnz == 0


def test_curvature_kernel_parameters_are_finite():
    params = CK.kernel_parameters(np.asarray([-0.31871453, 0.62221783,
                                               0.66094804, 0.64508620]))
    assert params["tau"] == np.float32(0.66094804)
    assert np.isfinite(params["tau"]) and params["tau"] > 0
