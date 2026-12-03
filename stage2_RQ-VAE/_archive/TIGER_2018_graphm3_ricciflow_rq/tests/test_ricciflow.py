"""Issue #536: discrete Ricci-flow coordinates, signs, degeneracy and bounds."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm3 as GM3  # noqa: E402
import ricciflow as RF  # noqa: E402


def _weighted(spec, n):
    rows, cols, values = [], [], []
    for i, j, weight in spec:
        rows += [i, j]
        cols += [j, i]
        values += [float(weight), float(weight)]
    return sparse.csr_matrix((values, (rows, cols)), shape=(n, n))


def _equal_weight_graph():
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
             (3, 4), (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7),
             (0, 8), (1, 9), (2, 10)]
    return _weighted([(u, v, 1.0) for u, v in edges], 11)


def _clique_and_bipartite(w_clique, w_bipartite):
    spec = []
    for u in range(4):
        for v in range(u + 1, 4):
            spec.append((u, v, w_clique))
    left, right = (4, 5, 6), (7, 8, 9)
    for u in left:
        for v in right:
            spec.append((u, v, w_bipartite))
    return _weighted(spec, 10)


def test_zero_curvature_reduces_bitwise_to_the_euclidean_pipeline():
    rng = np.random.default_rng(0)
    n = 80
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if rng.random() < 0.08]
    rows = [u for u, v in pairs] + [v for u, v in pairs]
    cols = [v for u, v in pairs] + [u for u, v in pairs]
    motif = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)),
                              shape=(n, n)).tocsr()
    ids = np.arange(n, dtype=np.int64)
    flow, gamma, edges = RF.flow_adjacency(motif)
    assert gamma == 0.0, gamma
    assert (flow - motif).nnz == 0
    assert np.array_equal(flow.data, motif.data)
    payload = RF.build_arrays(motif, ids, seed=11, rank=12)
    _, g_flow, degree = GC.diffusion_matrix(flow)
    _, g_ref, degree_ref = GC.diffusion_matrix(motif)
    assert (g_flow - g_ref).nnz == 0
    assert np.array_equal(degree, degree_ref)
    valid = degree > 0
    raw = GC.truncated_svd(g_ref, rank=12, seed=11).astype(np.float64)
    coords, mu, sd = GC.standardize(raw, valid)
    assert np.array_equal(payload["raw"], raw.astype(np.float32))
    assert np.array_equal(payload["coords"], coords.astype(np.float32))
    assert np.array_equal(payload["valid"], valid.astype(np.uint8))


def test_sign_adaptation_is_bidirectional_and_closed_form():
    positive = RF.flow_adjacency(_clique_and_bipartite(w_clique=5.0, w_bipartite=1.0))[1]
    negative = RF.flow_adjacency(_clique_and_bipartite(w_clique=1.0, w_bipartite=5.0))[1]
    assert positive > 0.2, positive
    assert negative < -0.2, negative
    assert positive <= RF.GAMMA_MAX and negative >= -RF.GAMMA_MAX


def test_same_degree_edges_can_solve_opposite_curvature_signs():
    graph = _clique_and_bipartite(w_clique=1.0, w_bipartite=1.0)
    edges = RF.forman_curvature(graph)
    degree = edges["degree"]
    kappa = edges["kappa"]
    same_degree = (degree[edges["rows"]] == degree[edges["cols"]])
    values = kappa[same_degree]
    assert np.any(values > 0.5) and np.any(values < -0.5), (values.min(), values.max())
    flow, gamma, _ = RF.flow_adjacency(graph)
    assert sparse.triu(flow, k=1).nnz == edges["kappa"].size
    multiplier = np.exp(-gamma * kappa)
    assert multiplier.min() >= np.exp(-RF.BOUND) - 1e-12
    assert multiplier.max() <= np.exp(RF.BOUND) + 1e-12


def test_flow_keeps_the_support_and_is_deterministic():
    graph = _clique_and_bipartite(w_clique=3.0, w_bipartite=1.0)
    first, gamma_a, _ = RF.flow_adjacency(graph)
    second, gamma_b, _ = RF.flow_adjacency(graph)
    assert gamma_a == gamma_b
    assert np.array_equal(first.toarray(), second.toarray())
    assert sparse.triu(first, k=1).nnz == sparse.triu(graph, k=1).nnz
    assert np.allclose(first.toarray(), first.toarray().T)
    assert np.all(first.toarray()[graph.toarray() == 0] == 0.0)


def test_real_triangle_motif_is_bounded_and_nonzero():
    graph = GC.load_adjacency()
    motif = RF.triangle_support(graph)
    flow, gamma, edges = RF.flow_adjacency(motif)
    assert gamma != 0.0
    assert abs(gamma) <= RF.GAMMA_MAX
    assert np.all(np.abs(gamma * edges["kappa"]) <= RF.BOUND + 1e-12)
    assert sparse.triu(flow, k=1).nnz == edges["kappa"].size
    assert (flow - motif).nnz > 0


def test_target_is_hash_bound_and_restandardises():
    target = GC.GraphTarget()
    assert target.seed == RF.SEED and target.rank == RF.RANK
    assert target.digest == GC.TARGET_DIGEST
    assert GC._sha256(target.path) == GC.TARGET_SHA256
    valid = target.valid
    expected = (target.raw[valid] - target.mu) / target.sd
    assert np.allclose(target.coords[valid], expected, atol=1e-5, rtol=0.0)
    assert np.all(target.coords[~valid] == 0.0)
    assert valid.mean() == pytest.approx(0.7913727071155009, abs=1e-12)


def test_issue_536_and_issue_488_targets_are_different_but_close():
    reference = ROOT / "results/research/issue488/motif_tri_coords.npz"
    with np.load(reference, allow_pickle=False) as data:
        ref_coords = np.asarray(data["coords"], dtype=np.float64)
        ref_valid = np.asarray(data["valid"], dtype=bool)
    target = GC.GraphTarget()
    assert np.array_equal(target.valid, ref_valid)
    assert not np.array_equal(target.coords, ref_coords.astype(np.float32))
    left = target.coords[target.valid].astype(np.float64)
    right = ref_coords[ref_valid]
    q_left, _ = np.linalg.qr(left)
    q_right, _ = np.linalg.qr(right)
    cosines = np.linalg.svd(q_left.T @ q_right, compute_uv=False)
    assert float(np.median(cosines)) > 0.8
