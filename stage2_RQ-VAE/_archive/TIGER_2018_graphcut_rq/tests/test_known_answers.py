"""Small hand-built known answers for the issue #471 normalized cut."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcut as G  # noqa: E402


def _graph(edges, n):
    rows, cols = [], []
    for left, right in edges:
        rows.extend((left, right))
        cols.extend((right, left))
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float64),
                              (rows, cols)), shape=(n, n))


def test_two_cliques_with_one_bridge():
    edges = []
    for start in (0, 5):
        edges.extend((start + i, start + j) for i in range(5) for j in range(i + 1, 5))
    edges.append((0, 5))
    part = G.normalized_cut_partition(_graph(edges, 10))
    assert part["feasible"] is True
    assert sorted(part["side_a"]) in ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])
    assert part["cross_edges"] == 1
    assert part["ncut"] == pytest.approx(2.0 / 21.0, abs=1e-12)


def test_star_with_isolated_node_records_the_isolate():
    part = G.normalized_cut_partition(_graph([(0, 1), (0, 2), (0, 3)], 5))
    assert part["feasible"] is True
    assert part["isolated_nodes"] == [4]
    assert sorted(part["side_a"] + part["side_b"]) == list(range(5))
    assert part["side_a"] and part["side_b"]
