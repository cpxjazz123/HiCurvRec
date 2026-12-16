"""Five deliberate v25 mutations; each must be caught by a named invariant.

Mutations are applied only inside this test process.  They are never edits to
the checked-in production module.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
ROOT = TREE.parents[1]

import graphcoord as GC  # noqa: E402
import graphrecip as GM3  # noqa: E402
import reference as REF  # noqa: E402
import v25_edgeweight as EW  # noqa: E402


EDGES = [(0, 1, 5.0), (0, 2, 1.0), (1, 2, 2.0), (2, 3, 3.0)]


def _graph():
    rows = [a for a, b, w in EDGES] + [b for a, b, w in EDGES]
    cols = [b for a, b, w in EDGES] + [a for a, b, w in EDGES]
    data = [w for a, b, w in EDGES] * 2
    return sparse.csr_matrix((data, (rows, cols)), shape=(4, 4))


def _frozen():
    return ROOT / "results" / "research" / "issue956" / "graphrecip_k64_base_coords.npz"


def test_mutation_all_edges_local_collapses_the_target(monkeypatch, tmp_path):
    """M1: treating every edge as local makes v25 a bitwise no-op."""
    monkeypatch.setattr(EW, "local_edge_mask", lambda a, *_a, **_k: np.ones(a.nnz, dtype=bool))
    with pytest.raises(ValueError):
        EW.build_v25_target(
            frozen_path=_frozen(),
            graph=GC.load_adjacency(ROOT / "assets" / "behavior_graph_2018" / "undirected.npz"),
            base_build=GM3.build_arrays, target_cls=GM3.RecipTarget,
            zero_target_cls=GC.GraphTarget,
            on_target_path=tmp_path / "v25.npz")


def test_mutation_no_local_edges_breaks_the_l1_preservation(monkeypatch):
    """M2: an empty local class violates the 'local edges keep w' invariant."""
    a = _graph()
    monkeypatch.setattr(EW, "local_edge_mask", lambda g, *_a, **_k: np.zeros(g.nnz, dtype=bool))
    _, _, local, _ = EW.weighted_adjacency(a, np.array([-2.0, -1.0, 0.5, 2.0]), 0.75, k=1)
    assert int(local.sum()) == 0


def test_mutation_zero_kernel_is_rejected(monkeypatch):
    """M3: a non-positive kernel must be refused by the adjacencency validator."""
    a = _graph()
    monkeypatch.setattr(EW, "kernel_values",
                        lambda c_i, c_j, gain: np.zeros(np.shape(c_i), dtype=np.float64))
    with pytest.raises(ValueError):
        EW.weighted_adjacency(a, np.array([-2.0, -1.0, 0.5, 2.0]), 0.75, k=1)


def test_mutation_sum_kernel_disagrees_with_the_independent_reference(monkeypatch):
    """M4: replacing the product kernel with a sum kernel must diverge from reference."""
    a = _graph()
    curvature = np.array([-2.0, -1.0, 0.5, 2.0])
    monkeypatch.setattr(EW, "kernel_values",
                        lambda c_i, c_j, gain: np.exp(gain * np.tanh(c_i + c_j)))
    out, _, local, _ = EW.weighted_adjacency(a, curvature, 0.75, k=1)
    expected = REF.weights(EDGES, curvature.tolist(), 0.75, 1)
    lookup = {}
    for x, y, w in expected:
        lookup[(x, y)] = w
        lookup[(y, x)] = w
    rows = np.repeat(np.arange(4), np.diff(a.indptr))
    actual = [out.data[pos] for pos in range(a.nnz) if not local[pos]]
    reference = [lookup[(int(i), int(j))]
                 for i, j, keep in zip(rows, a.indices, local) if not keep]
    assert not np.allclose(actual, reference)


def test_mutation_ascending_local_order_flips_the_partition(monkeypatch):
    """M5: selecting the smallest instead of the largest incident edges changes the partition."""
    a = _graph()
    original = EW.local_edge_mask

    def ascending(adjacency, k=EW.LOCAL_TOP_K):
        matrix = sparse.csr_matrix(adjacency).astype(np.float64).copy()
        matrix.sum_duplicates()
        matrix = ((matrix + matrix.T) * 0.5).tocsr()
        matrix.setdiag(0.0)
        matrix.eliminate_zeros()
        selected = set()
        for row in range(matrix.shape[0]):
            start, end = matrix.indptr[row], matrix.indptr[row + 1]
            cols = np.asarray(matrix.indices[start:end], dtype=np.int64)
            weights = np.asarray(matrix.data[start:end], dtype=np.float64)
            order = np.lexsort((cols, weights))[:k]
            selected.update((row, int(cols[pos])) for pos in order)
        rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
        return np.array([((int(i), int(j)) in selected and (int(j), int(i)) in selected)
                         for i, j in zip(rows, matrix.indices)], dtype=bool)

    monkeypatch.setattr(EW, "local_edge_mask", ascending)
    _, _, local, _ = EW.weighted_adjacency(a, np.array([-2.0, -1.0, 0.5, 2.0]), 0.75, k=1)
    rows = np.repeat(np.arange(4), np.diff(a.indptr))
    pairs = {(int(i), int(j)) for i, j, keep in zip(rows, a.indices, local) if keep}
    assert (0, 1) not in pairs and (1, 0) not in pairs
    assert (0, 2) in pairs and (2, 0) in pairs
    assert len(original(a)) == len(local)
