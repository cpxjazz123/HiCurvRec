"""Mutation/guard tests for issue #471."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcut as G  # noqa: E402


def _csr(edges, n, weights=None):
    rows, cols, values = [], [], []
    for index, (left, right) in enumerate(edges):
        weight = 1.0 if weights is None else weights[index]
        rows.extend((left, right))
        cols.extend((right, left))
        values.extend((weight, weight))
    return sparse.csr_matrix((values, (rows, cols)), shape=(n, n))


def test_asymmetric_graph_mutation_is_rejected():
    matrix = _csr([(0, 1), (1, 2)], 3)
    matrix = matrix.tolil()
    matrix[0, 1] = 0.0
    with pytest.raises(ValueError):
        G.normalized_cut_partition(matrix.tocsr())


def test_removing_bridge_changes_the_cut_line():
    edges = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    edges += [(5 + i, 5 + j) for i in range(5) for j in range(i + 1, 5)]
    bridge = _csr(edges + [(0, 5)], 10)
    split = G.normalized_cut_partition(bridge)
    isolated = _csr(edges, 10)
    components = G.normalized_cut_partition(isolated)
    assert split["feasible"] and components["feasible"]
    assert split["cross_edges"] == 1 and components["cross_edges"] == 0
    assert split["ncut"] > 0.0 and components["ncut"] == 0.0


def test_threshold_control_switches_the_branch():
    rng = np.random.default_rng(44)
    features = rng.normal(size=(24, 6)).astype(np.float32)
    ids = np.arange(24, dtype=np.int64)
    adjacency = _csr([(i, i + 1) for i in range(23)], 24)
    zero, zero_meta = G.build_first_level_centers(
        features, ids, adjacency, ids, n_clusters=4, threshold=999)
    split, split_meta = G.build_first_level_centers(
        features, ids, adjacency, ids, n_clusters=4, threshold=5)
    expected = KMeans(n_clusters=4, n_init="auto", random_state=42).fit(
        features).cluster_centers_.astype(np.float32)
    assert zero_meta["mode"] == "zero_structure"
    assert np.array_equal(zero, expected)
    assert split_meta["mode"] in {"normalized_cut", "zero_structure"}
    assert split.shape == zero.shape == (4, 6)
    assert split_meta["duplicate_pairs"] == 0


def test_nonfinite_features_are_rejected():
    features = np.zeros((12, 4), dtype=np.float32)
    features[0, 0] = np.nan
    ids = np.arange(12, dtype=np.int64)
    adjacency = _csr([(i, i + 1) for i in range(11)], 12)
    with pytest.raises(ValueError):
        G.build_first_level_centers(features, ids, adjacency, ids, n_clusters=3)
