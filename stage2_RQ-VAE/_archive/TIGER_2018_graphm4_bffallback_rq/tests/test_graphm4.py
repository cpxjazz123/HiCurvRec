"""Issue #1195: 4-cycle participation screening and edge weighting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/stage2_runtime/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm4 as GM4  # noqa: E402


def _undirected(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _assert_weights(edges, n, expected):
    matrix = GM4.four_cycle_edge_weights(_undirected(edges, n)).tocoo()
    actual = {(min(u, v), max(u, v)): int(round(w)) for u, v, w in zip(matrix.row, matrix.col, matrix.data)}
    assert actual == expected


def test_single_four_cycle_keeps_four_edges_weight_one():
    _assert_weights([(0, 1), (1, 2), (2, 3), (3, 0)], 4,
                    {(0, 1): 1, (1, 2): 1, (2, 3): 1, (0, 3): 1})


def test_dangling_edge_with_zero_cycles_is_removed():
    _assert_weights([(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)], 5,
                    {(0, 1): 1, (1, 2): 1, (2, 3): 1, (0, 3): 1})


def test_shared_edge_of_two_four_cycles_gets_weight_two():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (0, 1), (1, 4), (4, 5), (5, 0)]
    _assert_weights(edges, 6,
                    {(0, 1): 2, (1, 2): 1, (2, 3): 1, (0, 3): 1,
                     (1, 4): 1, (4, 5): 1, (0, 5): 1})


def test_weighted_graph_is_symmetric_and_has_no_diagonal():
    graph = _undirected([(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)], 5)
    mot = GM4.four_cycle_edge_weights(graph)
    assert (mot - mot.T).nnz == 0
    assert np.all(mot.diagonal() == 0.0)
    assert np.all(mot.data > 0.0)


def test_a_forest_has_no_cycle_edges():
    assert GM4.four_cycle_edge_weights(_undirected([(0, 1), (1, 2), (2, 3)], 4)).nnz == 0


def test_histogram_reports_original_and_cycle_edges():
    stats = GM4.histogram(_undirected([(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)], 5))
    assert stats["edges_original_undirected"] == 5
    assert stats["edges_cycle_undirected"] == 4
    assert stats["cycle_weight_sum"] == 4.0
    assert stats["cycle_weight_min"] == 1.0
    assert stats["cycle_weight_max"] == 1.0


def test_the_real_target_is_hash_bound():
    host_root = TREE.parents[1]
    if not (host_root / "assets/behavior_graph_2018/undirected.npz").is_file():
        pytest.skip("host behavior graph is not available")
    import bftarget as BT
    target_path = host_root.joinpath(*BT.TARGET_REL)
    if not target_path.is_file() or BT.TARGET_SHA256 == "":
        pytest.skip("group3 target has not been built on this host")
    assert GC._sha256(target_path) == BT.TARGET_SHA256
    target = GC.GraphTarget(target_path)
    stats = json.loads((ROOT / "results/research/issue1196/groups_stats.json").read_text())
    assert int(target.valid.sum()) == stats["groups"]["group3"]["valid_nodes"]
    assert target.coords.shape == (9922, 32)
    assert np.all(target.coords[~target.valid] == 0.0)
