"""Issue #1187: Forman curvature, gradient transport, and T64 zero-flow tests."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import graphcoord as GC  # noqa: E402
import v64_target as V64  # noqa: E402

pytestmark = pytest.mark.skipif(
    not V64.PHASE1_TARGET.is_file()
    or not (ROOT / "assets/behavior_graph_2018/undirected.npz").is_file(),
    reason="host v64 graph/Phase-1 target is not available",
)


def _graph(edges, n):
    rows = np.asarray([a for a, _ in edges], dtype=np.int64)
    cols = np.asarray([b for _, b in edges], dtype=np.int64)
    data = np.ones(len(edges), dtype=np.float64)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    return (matrix + matrix.T).tocsr()


def test_forman_same_degree_different_triangles():
    # 0-1-2 is a triangle; 0-3 and 3-4 are a tail.  Edges (0,1) and (0,3)
    # have endpoint degrees 3 and 2 on the 0 side, but differ by one triangle.
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2), (0, 3), (3, 4)], 5))
    t = V64.triangle_counts(b)
    f = V64.forman_curvature(b, t)
    assert int(t[0, 1]) == 1
    assert int(t[0, 3]) == 0
    assert float(f[0, 1]) == 2.0
    assert float(f[0, 3]) == -1.0


def test_triangle_only_graph_has_zero_flow_and_bitwise_t0():
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2)], 3))
    t0 = np.arange(3 * V64.RANK, dtype=np.float32).reshape(3, V64.RANK) / 1000.0
    valid = np.ones(3, dtype=bool)
    arrays, identity = V64.build_target(b, t0=t0, valid=valid,
                                        item_ids=np.arange(3, dtype=np.int64))
    # Every triangle edge has degree 2 and one incident triangle: F=3.
    assert identity["zero_flow"] is True
    assert np.array_equal(arrays["coords"], t0)
    assert np.array_equal(arrays["g"], np.zeros_like(t0))


def test_no_triangle_graph_has_zero_flow():
    b = V64.binary_adjacency(_graph([(0, 1), (2, 3)], 4))
    t0 = np.arange(4 * V64.RANK, dtype=np.float32).reshape(4, V64.RANK) / 1000.0
    arrays, identity = V64.build_target(b, t0=t0, valid=np.ones(4, dtype=bool),
                                        item_ids=np.arange(4, dtype=np.int64))
    assert identity["zero_flow"] is True
    assert np.array_equal(arrays["coords"], t0)


def test_zero_flow_is_deterministic_and_hashes_are_stable():
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2)], 3))
    t0 = np.linspace(-1, 1, 3 * V64.RANK, dtype=np.float32).reshape(3, V64.RANK)
    a = V64.build_target(b, t0=t0, valid=np.ones(3, dtype=bool),
                         item_ids=np.arange(3, dtype=np.int64))
    c = V64.build_target(b, t0=t0, valid=np.ones(3, dtype=bool),
                         item_ids=np.arange(3, dtype=np.int64))
    assert a[1]["target_digest"] == c[1]["target_digest"]
    assert np.array_equal(a[0]["coords"], c[0]["coords"])


def test_real_target_hash_and_graph_target_contract():
    identity = V64.load_identity()
    assert identity["zero_flow"] is False
    assert identity["items"] == 9922
    assert identity["valid"] == 2052
    target_path = V64.GC.repo_root().joinpath(*V64.TARGET_REL)
    assert hashlib.sha256(target_path.read_bytes()).hexdigest() == identity["target_sha256"]
    target = GC.GraphTarget(target_path)
    assert target.digest == identity["target_digest"]
    assert np.array_equal(target.coords, target.raw)
    assert np.any(np.abs(target.coords[target.valid] - np.asarray(np.load(V64.PHASE1_TARGET)["coords"], dtype=np.float32)[target.valid]) > 0)

def test_gradient_uses_center_edge_difference_not_opposite_edge():
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2), (0, 3), (0, 4)], 5))
    f = V64.forman_curvature(b)
    h = np.linspace(-1, 1, 5 * V64.RANK, dtype=np.float64).reshape(5, V64.RANK)
    g, tri_count, scale = V64.curvature_gradient(b, f, h, np.ones(5, dtype=bool))
    denom = max(1.0, float(tri_count[0]) * scale)
    expected = (float(f[0, 1]) - float(f[0, 2])) * (h[1] - h[2]) / denom
    assert np.allclose(g[0], expected, atol=1e-12)

def test_zero_curvature_edge_is_retained_and_counted():
    # Triangle 0-1-2 with extra leaves: d=(4,3,2), so F_01=0, while
    # F_02=1 and F_12=2.  The zero edge must stay in the Forman matrix.
    b = V64.binary_adjacency(_graph(
        [(0, 1), (1, 2), (0, 2), (0, 3), (0, 4), (1, 5)], 6))
    f = V64.forman_curvature(b)
    assert float(f[0, 1]) == 0.0
    assert (0, 1) in {(int(i), int(j)) for i, j in zip(
        np.repeat(np.arange(f.shape[0]), np.diff(f.indptr)), f.indices)}
    t0 = np.arange(6 * V64.RANK, dtype=np.float32).reshape(6, V64.RANK) / 1000.0
    g, tri_count, _ = V64.curvature_gradient(b, f, t0, np.ones(6, dtype=bool))
    assert int(tri_count.sum()) == 3
    assert np.any(g != 0.0)


def test_all_zero_curvature_differences_are_bitwise_t0():
    # A zero Forman matrix is the direct all-zero-curvature case.  (A simple
    # triangle cannot have all three endpoint degree sums equal to 7 with
    # integer degrees, so this is tested at the transport contract boundary.)
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2)], 3))
    f = sparse.csr_matrix(b.shape, dtype=np.float64)
    t0 = np.arange(3 * V64.RANK, dtype=np.float32).reshape(3, V64.RANK) / 1000.0
    g, _, _ = V64.curvature_gradient(b, f, t0, np.ones(3, dtype=bool))
    assert not np.any(g)
    assert np.array_equal(t0 + g, t0)


def test_zero_curvature_edge_in_triangle_keeps_full_gradient_truth():
    # Triangle 0-1-2 with tails: d=(3,4,2), so F_01=0, F_02=2, F_12=1.
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2), (0, 3), (1, 4), (1, 5)], 6))
    f = V64.forman_curvature(b)
    assert float(f[0, 1]) == 0.0
    h = np.linspace(-1, 1, 6 * V64.RANK, dtype=np.float64).reshape(6, V64.RANK)
    g, tri_count, scale = V64.curvature_gradient(b, f, h, np.ones(6, dtype=bool))
    denom = max(1.0, float(tri_count[0]) * scale)
    expected = (float(f[0, 1]) - float(f[0, 2])) * (h[1] - h[2]) / denom
    assert np.allclose(g[0], expected, atol=1e-12)


def test_real_cycle_has_zero_flow_through_full_build_target():
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 5))
    t0 = np.linspace(-1, 1, 5 * V64.RANK, dtype=np.float32).reshape(5, V64.RANK)
    arrays, identity = V64.build_target(b, t0=t0, valid=np.ones(5, dtype=bool),
                                        item_ids=np.arange(5, dtype=np.int64))
    assert identity["zero_flow"] is True
    assert np.array_equal(arrays["coords"], t0)


def test_real_k4_equicurvature_triangle_is_bitwise_t0():
    edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    b = V64.binary_adjacency(_graph(edges, 4))
    t0 = np.linspace(-1, 1, 4 * V64.RANK, dtype=np.float32).reshape(4, V64.RANK)
    arrays, identity = V64.build_target(b, t0=t0, valid=np.ones(4, dtype=bool),
                                        item_ids=np.arange(4, dtype=np.int64))
    assert identity["zero_flow"] is True
    assert np.array_equal(arrays["coords"], t0)
