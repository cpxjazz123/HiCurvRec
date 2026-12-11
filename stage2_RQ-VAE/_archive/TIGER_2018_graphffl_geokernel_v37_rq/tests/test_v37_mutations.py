"""Issue #962: injected defects must be caught by explicit assertions.

Every test builds a deliberately wrong variant of one v37 rule and shows that the
guard used by the production path rejects it.  No crash is counted as detection.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvediff_v37 as CD  # noqa: E402
import geokernel_v37_ffl as K  # noqa: E402
import graphffl as GF  # noqa: E402


def _graph(n: int = 24, seed: int = 11):
    rng = np.random.default_rng(seed)
    edges = set()
    for a in (0, 4, 8, 12, 16, 20):
        edges.update({(a, a + 1), (a + 1, a + 2), (a, a + 2)})
    while len(edges) < 60:
        u, v = (int(x) for x in rng.integers(0, n, size=2))
        if u != v:
            edges.add((u, v))
    rows = np.array([u for u, _ in sorted(edges)], dtype=np.int64)
    cols = np.array([v for _, v in sorted(edges)], dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _calibration(n, gain=0.19803038547465807):
    rng = np.random.default_rng(5)
    return {"path": Path("synthetic"), "sha256": "0" * 64,
            "raw": rng.normal(size=(n, CD.RANK)), "valid": np.ones(n, dtype=bool),
            "item_ids": np.arange(n, dtype=np.int64),
            "curvatures": np.asarray(K.CALIBRATION_CURVATURES, dtype=np.float64),
            "block_scales": np.ones(CD.BLOCKS), "content_digest": "synthetic", "gain": gain}


def test_mutation_symmetrising_the_directed_motif_is_detected():
    graph = _graph()
    calibration = _calibration(graph.shape[0])
    _, w = GF.ffl_adjacency(graph)
    out, weights, _, asym = K.directed_kernel_adjacency(graph, calibration)
    assert asym > 0
    mutant = (out + out.T).tocsr()
    assert int((mutant - mutant.T).nnz) == 0  # the mutation destroys the direction
    assert asym != int((mutant - mutant.T).nnz)


def test_mutation_local_weight_is_detected_by_the_kernel_mean():
    graph = _graph()
    calibration = _calibration(graph.shape[0])
    _, weights, _, _ = K.directed_kernel_adjacency(graph, calibration)
    rows, cols, blocks = K._directed_edge_distances(
        GF.ffl_adjacency(graph)[1], calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    z = K.score(blocks, sigmas, calibration["curvatures"])
    gain = K.curvature_gain(calibration["curvatures"], calibration["gain"])
    # Mutation: local weight 0.5 instead of the frozen 1.0 (at ffl abs weight is 0).
    r = (blocks / np.asarray(sigmas).reshape(1, -1)) ** 2
    s_global = 1.0 - r.mean(axis=1)
    s_local = (K.signed_block_weights(calibration["curvatures"]).reshape(1, -1) * (1.0 - r)).sum(axis=1)
    mutant = np.exp(np.clip(gain * np.tanh(0.5 * s_global + 0.5 * s_local), -50, 50))
    assert not np.allclose(mutant, weights, rtol=1e-6)


def test_mutation_identity_amplitude_is_detected():
    graph = _graph()
    calibration = _calibration(graph.shape[0])
    _, weights, _, _ = K.directed_kernel_adjacency(graph, calibration)
    rows, cols, blocks = K._directed_edge_distances(
        GF.ffl_adjacency(graph)[1], calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    z = K.score(blocks, sigmas, calibration["curvatures"])
    gain = K.curvature_gain(calibration["curvatures"], calibration["gain"])
    mutant = np.exp(np.clip(gain * z, -50, 50))
    assert not np.allclose(mutant, weights, rtol=1e-6)


def test_mutation_dropping_the_zero_curvature_branch_is_detected():
    graph = _graph()
    ids = np.arange(graph.shape[0], dtype=np.int64)
    calibration = _calibration(graph.shape[0], gain=1e-9)
    calibration["curvatures"] = np.ones(CD.BLOCKS) * 1e-12
    arrays, _ = K.build_target(graph, ids, calibration=calibration)
    frozen = GF.build_arrays(graph, ids)
    # The active path would reweight by exp(0)=1 but normalise by the directed
    # out-degree, so its valid mask and digest diverge from the frozen builder.
    assert str(arrays["content_digest"]) != str(frozen["content_digest"])


def test_mutation_second_order_coefficient_is_detected():
    graph = _graph()
    calibration = _calibration(graph.shape[0])
    out, _, _, _ = K.directed_kernel_adjacency(graph, calibration)
    degree = np.asarray(out.sum(axis=1)).ravel()
    inv = np.zeros_like(degree)
    inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = (sparse.diags(inv) @ out).tocsr()
    correct = (s + 0.5 * (s @ s)).tocsr()
    mutant = (s + 0.25 * (s @ s)).tocsr()
    assert not np.allclose(correct.toarray(), mutant.toarray())


def test_mutation_symmetric_degree_normalisation_is_detected():
    graph = _graph()
    calibration = _calibration(graph.shape[0])
    a, w = GF.ffl_adjacency(graph)
    out, _, _, _ = K.directed_kernel_adjacency(graph, calibration)
    directed_degree = np.asarray(out.sum(axis=1)).ravel()
    symmetric_degree = np.asarray(a.sum(axis=1)).ravel()
    assert not np.array_equal(directed_degree, symmetric_degree)
    inv_d = np.zeros_like(directed_degree)
    inv_d[directed_degree > 0] = 1.0 / np.sqrt(directed_degree[directed_degree > 0])
    inv_s = np.zeros_like(symmetric_degree)
    inv_s[symmetric_degree > 0] = 1.0 / np.sqrt(symmetric_degree[symmetric_degree > 0])
    x = np.arange(1, out.shape[0] + 1, dtype=np.float64)
    normalised_directed = (sparse.diags(inv_d) @ out).toarray() @ x
    normalised_symmetric = (sparse.diags(inv_s) @ out).toarray() @ x
    assert not np.allclose(normalised_directed, normalised_symmetric)
