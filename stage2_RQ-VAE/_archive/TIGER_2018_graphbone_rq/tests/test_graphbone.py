"""Issue #480: graphbone skeleton and L1 center acceptance tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphbone as G  # noqa: E402


def _clique(offset: int, size: int) -> np.ndarray:
    nodes = np.arange(offset, offset + size)
    return nodes


def _two_cliques_one_bridge() -> sparse.csr_matrix:
    left = _clique(0, 4)
    right = _clique(4, 4)
    edges = [(int(a), int(b)) for a in left for b in left if a < b]
    edges += [(int(a), int(b)) for a in right for b in right if a < b]
    edges.append((3, 4))
    rows = np.array([a for a, _ in edges] + [b for _, b in edges])
    cols = np.array([b for _, b in edges] + [a for a, _ in edges])
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(8, 8))


def test_two_cliques_connected_by_one_edge_yield_two_skeletons():
    adjacency = _two_cliques_one_bridge()
    result = G.skeleton_components(adjacency, np.arange(8))
    assert result["feasible"] is True
    assert len(result["components"]) == 2
    assert sorted(len(part) for part in result["components"]) == [4, 4]
    assert len(result["anchors"]) == 4


def test_complete_k4_backbone_and_anchor_count():
    adjacency = sparse.csr_matrix(np.ones((4, 4)) - np.eye(4))
    result = G.skeleton_components(adjacency, np.arange(4))
    assert result["feasible"] is True
    assert result["skeleton_size"] == 4
    assert len(result["anchors"]) == 2


def test_star_k13_is_one_backbone():
    rows = np.array([0, 1, 0, 2, 0, 3])
    cols = np.array([1, 0, 2, 0, 3, 0])
    adjacency = sparse.csr_matrix((np.ones(6), (rows, cols)), shape=(4, 4))
    result = G.skeleton_components(adjacency, np.arange(4))
    assert result["feasible"] is True
    assert result["skeleton_size"] == 4
    assert len(result["anchors"]) == 2
    assert len(result["components"]) == 1


def test_empty_graph_is_no_backbone():
    adjacency = sparse.csr_matrix((6, 6), dtype=np.float64)
    result = G.skeleton_components(adjacency, np.arange(6))
    assert result["feasible"] is False
    assert result["reason"] == "no_backbone"


def test_zero_structure_returns_exact_baseline_kmeans_centers():
    rng = np.random.default_rng(42)
    rows, dim, clusters = 512, 8, 256
    encoded = rng.normal(size=(rows, dim)).astype(np.float32)
    km = KMeans(n_clusters=clusters, n_init="auto", random_state=42).fit(encoded)
    adjacency = sparse.csr_matrix((rows, rows), dtype=np.float64)
    centers, receipt = G.build_l1_centers(
        encoded, km.labels_, np.arange(rows), adjacency, np.arange(rows),
        n_clusters=clusters, seed=42, baseline_centers=km.cluster_centers_)
    assert np.array_equal(centers, np.asarray(km.cluster_centers_, dtype=np.float32))
    assert receipt["actual_centers"] == 256
    assert receipt["duplicate_pairs"] == 0
    assert receipt["no_backbone_codes"] == 256


def test_backbone_centers_are_distinct_and_conserved():
    # Two dense groups connected by a bridge, repeated over enough codes to keep
    # the 256-center budget exercisable.
    n_codes, per_code = 256, 8
    adjacency = sparse.lil_matrix((n_codes * per_code, n_codes * per_code), dtype=np.float64)
    encoded = np.zeros((n_codes * per_code, 4), dtype=np.float32)
    labels = np.repeat(np.arange(n_codes), per_code)
    for code in range(n_codes):
        base = code * per_code
        nodes = np.arange(base, base + per_code)
        for a in nodes:
            for b in nodes:
                if a < b:
                    adjacency[a, b] = 1
                    adjacency[b, a] = 1
        adjacency[base + 3, base + 4] = 1
        adjacency[base + 4, base + 3] = 1
        encoded[nodes, 0] = np.linspace(0.0, 1.0, per_code)
        encoded[nodes, 1] = code % 3
    centers, receipt = G.build_l1_centers(
        encoded, labels, np.arange(n_codes * per_code), adjacency.tocsr(),
        np.arange(n_codes * per_code), n_clusters=256, seed=42,
        baseline_centers=KMeans(n_clusters=256, n_init="auto", random_state=42).fit(encoded).cluster_centers_)
    assert centers.shape == (256, 4)
    assert receipt["actual_centers"] == 256
    assert receipt["duplicate_pairs"] == 0
    assert 0 <= receipt["backbone_codes"] <= 256
