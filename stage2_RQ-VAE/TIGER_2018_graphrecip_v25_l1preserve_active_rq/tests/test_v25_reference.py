"""Independent reference vs production for the v25 partition and weights."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import reference as REF  # noqa: E402
import v25_edgeweight as EW  # noqa: E402


EDGES = [
    (0, 1, 5.0), (0, 2, 1.0),
    (1, 2, 2.0), (2, 3, 3.0),
]


def _matrix():
    rows = [a for a, b, w in EDGES] + [b for a, b, w in EDGES]
    cols = [b for a, b, w in EDGES] + [a for a, b, w in EDGES]
    data = [w for a, b, w in EDGES] * 2
    return sparse.csr_matrix((data, (rows, cols)), shape=(4, 4))


def _undirected(pairs):
    return {tuple(sorted(pair)) for pair in pairs}


def test_reference_partition_matches_production():
    adjacency = _matrix()
    local = EW.local_edge_mask(adjacency, k=1)
    expected = REF.local_pairs(EDGES, 1)
    rows = np.repeat(np.arange(4), np.diff(adjacency.indptr))
    actual = {(int(i), int(j)) for i, j, keep in zip(rows, adjacency.indices, local) if keep}
    assert _undirected(actual) == _undirected(expected)


def test_reference_long_range_weights_match_production():
    adjacency = _matrix()
    curvature = np.array([-2.0, -1.0, 0.5, 2.0])
    out, kernel, local, _ = EW.weighted_adjacency(adjacency, curvature, 0.75, k=1)
    expected = REF.weights(EDGES, curvature.tolist(), 0.75, 1)
    lookup = {}
    for a, b, w in expected:
        lookup[(a, b)] = w
        lookup[(b, a)] = w
    rows = np.repeat(np.arange(4), np.diff(adjacency.indptr))
    cols = adjacency.indices
    assert np.allclose(out.data, [lookup[(int(i), int(j))] for i, j in zip(rows, cols)])
    for i, j, factor, keep in zip(rows, cols, kernel, local):
        original = lookup[(int(i), int(j))]
        if keep:
            assert factor == 1.0
        else:
            assert np.isclose(factor * adjacency[int(i), int(j)], original)
