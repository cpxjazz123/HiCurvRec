"""Independent dense reference agreement for issue #471."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcut as G  # noqa: E402
import graphcut_reference as R  # noqa: E402


def _graph(edges, n):
    rows, cols = [], []
    for left, right in edges:
        rows.extend((left, right))
        cols.extend((right, left))
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float64),
                              (rows, cols)), shape=(n, n))


def _k5_bridge():
    edges = []
    for start in (0, 5):
        edges.extend((start + i, start + j) for i in range(5) for j in range(i + 1, 5))
    edges.append((0, 5))
    return _graph(edges, 10)


def test_fiedler_vector_matches_dense_reference():
    matrix = _k5_bridge()
    sparse_vector = G.fiedler_vector(matrix)
    dense_vector = R.fiedler_dense(matrix.toarray())
    assert np.allclose(sparse_vector, dense_vector, atol=1e-12)


def test_cut_values_match_dense_reference():
    matrix = _k5_bridge()
    part = G.normalized_cut_partition(matrix)
    cut = R.cut_dense(matrix.toarray(), part["side_a"], part["side_b"])
    assert part["cross_edges"] == cut["cross_edges"]
    assert part["vol_a"] == pytest.approx(cut["vol_a"])
    assert part["vol_b"] == pytest.approx(cut["vol_b"])
    assert part["ncut"] == pytest.approx(cut["ncut"])


def test_weighted_random_graph_matches_reference():
    rng = np.random.default_rng(31)
    rows, cols, values = [], [], []
    for left in range(12):
        for right in range(left + 1, 12):
            if rng.random() < 0.35:
                weight = float(rng.uniform(0.5, 2.0))
                rows.extend((left, right))
                cols.extend((right, left))
                values.extend((weight, weight))
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(12, 12))
    sparse_vector = G.fiedler_vector(matrix)
    dense_vector = R.fiedler_dense(matrix.toarray())
    assert np.allclose(sparse_vector, dense_vector, atol=1e-10)
