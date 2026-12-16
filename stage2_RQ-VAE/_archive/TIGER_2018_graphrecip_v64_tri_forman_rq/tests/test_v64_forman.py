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
    f = V64.forman_curvature(b)
    assert np.all(f.data == 0.0)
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

def test_c5_all_edges_have_zero_forman_curvature():
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 5))
    f = V64.forman_curvature(b)
    for i, j in zip(*b.nonzero()[:2]):
        if int(i) < int(j):
            assert float(f[i, j]) == 0.0


def test_f0_triangle_gradient_through_full_build_target():
    b = V64.binary_adjacency(_graph([(0, 1), (1, 2), (0, 2), (0, 3), (1, 4), (1, 5)], 6))
    t0 = np.linspace(-1, 1, 6 * V64.RANK, dtype=np.float32).reshape(6, V64.RANK)
    arrays, identity = V64.build_target(b, t0=t0, valid=np.ones(6, dtype=bool),
                                        item_ids=np.arange(6, dtype=np.int64))
    g = np.asarray(arrays["g"], dtype=np.float64)
    f = V64.forman_curvature(b)
    tri_count = V64.curvature_gradient(b, f, t0.astype(np.float64), np.ones(6, dtype=bool))[1]
    scale = float(np.linalg.norm(t0, axis=1).mean())
    denom = max(1.0, int(tri_count[0]) * scale)
    expected = (float(f[0, 1]) - float(f[0, 2])) * (np.asarray(t0[1], dtype=np.float64) - np.asarray(t0[2], dtype=np.float64)) / denom
    assert np.allclose(g[0], expected, atol=1e-12)
    assert np.allclose(np.asarray(arrays["coords"][0], dtype=np.float64),
                       np.asarray(t0[0], dtype=np.float64) + expected, atol=1e-6)


def test_eight_small_graph_forman_truth_table():
    cases = {
        "dyad": ([(0, 1)], 2, 2.0),
        "triangle": ([(0, 1), (1, 2), (0, 2)], 3, 3.0),
        "C4": ([(0, 1), (1, 2), (2, 3), (3, 0)], 4, 0.0),
        "K4": ([(i, j) for i in range(4) for j in range(i + 1, 4)], 4, 4.0),
        "star": ([(0, 1), (0, 2), (0, 3)], 4, 0.0),
        "P4": ([(0, 1), (1, 2), (2, 3)], 4, None),
        "K2,3": ([(i, 2 + j) for i in range(2) for j in range(3)], 5, -1.0),
        "K3,3": ([(i, 3 + j) for i in range(3) for j in range(3)], 6, -2.0),
    }
    for name, (edges, n, expected) in cases.items():
        b = V64.binary_adjacency(_graph(edges, n))
        f = V64.forman_curvature(b)
        if name == "P4":
            expected_edges = {(0, 1): 1.0, (1, 2): 0.0, (2, 3): 1.0}
        else:
            expected_edges = {(i, j): expected for i, j in edges}
        for (i, j), value in expected_edges.items():
            assert float(f[i, j]) == value, (name, i, j)
            assert float(f[j, i]) == value, (name, i, j)

def test_eight_known_graph_forman_truth_table():
    cases = {
        "dyad": ([(0, 1)], 2, {(0, 1): 2.0}),
        "triangle": ([(0, 1), (1, 2), (0, 2)], 3, {(0, 1): 3.0, (0, 2): 3.0, (1, 2): 3.0}),
        "C4": ([(0, 1), (1, 2), (2, 3), (3, 0)], 4,
               {(0, 1): 0.0, (1, 2): 0.0, (2, 3): 0.0, (3, 0): 0.0}),
        "K4": ([(i, j) for i in range(4) for j in range(i + 1, 4)], 4,
               {edge: 4.0 for edge in [(i, j) for i in range(4) for j in range(i + 1, 4)]}),
        "star": ([(0, 1), (0, 2), (0, 3), (0, 4)], 5, {(0, 1): -1.0, (0, 2): -1.0, (0, 3): -1.0, (0, 4): -1.0}),
        "P4": ([(0, 1), (1, 2), (2, 3)], 4,
               {(0, 1): 1.0, (1, 2): 0.0, (2, 3): 1.0}),
        "K2,3": ([(i, 2 + j) for i in range(2) for j in range(3)], 5,
                 {(i, 2 + j): -1.0 for i in range(2) for j in range(3)}),
        "K3,3": ([(i, 3 + j) for i in range(3) for j in range(3)], 6,
                 {(i, 3 + j): -2.0 for i in range(3) for j in range(3)}),
    }
    for name, (edges, n, truth) in cases.items():
        b = V64.binary_adjacency(_graph(edges, n))
        f = V64.forman_curvature(b)
        for (u, v), expected in truth.items():
            assert float(f[u, v]) == pytest.approx(expected), (name, u, v)


def test_f_zero_asymmetric_triangle_through_full_build_target():
    # d=(4,3,2): F_01=0; the complete target path must still produce g.
    b = V64.binary_adjacency(_graph(
        [(0, 1), (1, 2), (0, 2), (0, 3), (0, 4), (1, 5)], 6))
    t0 = np.linspace(-1, 1, 6 * V64.RANK, dtype=np.float32).reshape(6, V64.RANK)
    arrays, identity = V64.build_target(b, t0=t0, valid=np.ones(6, dtype=bool),
                                        item_ids=np.arange(6, dtype=np.int64))
    assert identity["zero_flow"] is False
    assert not np.array_equal(arrays["coords"], t0)
    assert np.any(arrays["g"][0] != 0.0)
