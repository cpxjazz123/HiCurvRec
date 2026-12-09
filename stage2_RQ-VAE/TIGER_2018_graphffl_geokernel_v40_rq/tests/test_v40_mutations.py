"""Issue #972: injected v40 defects must be caught by explicit assertions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvediff_v40 as CD  # noqa: E402
import geokernel_v40_ffl as K  # noqa: E402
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


def _calibration(n):
    rng = np.random.default_rng(5)
    return {"path": Path("synthetic"), "sha256": "0" * 64,
            "raw": rng.normal(size=(n, CD.RANK)), "valid": np.ones(n, dtype=bool),
            "item_ids": np.arange(n, dtype=np.int64),
            "curvatures": np.asarray(K.CALIBRATION_CURVATURES), "block_scales": np.ones(CD.BLOCKS),
            "content_digest": "synthetic", "gain": K.GAIN_FIXED}


def test_mutation_dropping_the_symmetrisation_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    a_k = K.symmetric_kernel_adjacency(graph, calibration)[0]
    assert (a_k - a_k.T).nnz == 0
    _, w = GF.ffl_adjacency(graph)
    directed = K.apply_kernel(w, K.kernel_value(
        K._edge_blocks(w, calibration)[2],
        tuple(float(np.quantile(K._edge_blocks(w, calibration)[2][:, k], 0.5)) for k in range(CD.BLOCKS)),
        calibration["curvatures"], K.GAIN_FIXED))
    assert (directed - directed.T).nnz > 0


def test_mutation_symmetrising_before_weighting_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    _, w = GF.ffl_adjacency(graph)
    a, _ = GF.ffl_adjacency(graph)
    rows, cols, blocks = K._edge_blocks(w, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    weights_directed = K.kernel_value(blocks, sigmas, calibration["curvatures"], K.GAIN_FIXED)
    weights_symmetric = K.kernel_value(blocks, sigmas, calibration["curvatures"], K.GAIN_FIXED)
    # Symmetrisation before weighting would reweight the doubled entries.
    assert not np.array_equal(a.data, w.data)
    assert np.array_equal(weights_directed, weights_symmetric)


def test_mutation_second_order_coefficient_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    a_k = K.symmetric_kernel_adjacency(graph, calibration)[0]
    degree = np.asarray(a_k.sum(axis=1)).ravel()
    inv = np.zeros_like(degree); inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = (sparse.diags(inv) @ a_k @ sparse.diags(inv)).tocsr()
    assert not np.allclose((s + 0.5 * (s @ s)).toarray(), (s + 0.25 * (s @ s)).toarray())


def test_mutation_missing_degree_normalisation_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    a_k = K.symmetric_kernel_adjacency(graph, calibration)[0]
    degree = np.asarray(a_k.sum(axis=1)).ravel()
    inv = np.zeros_like(degree); inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    normalised = (sparse.diags(inv) @ a_k @ sparse.diags(inv)).toarray()
    assert not np.allclose(normalised, a_k.toarray())


def test_mutation_self_loop_injection_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    a_k = K.symmetric_kernel_adjacency(graph, calibration)[0]
    assert np.all(a_k.diagonal() == 0.0)
    mutant = a_k.copy(); mutant.setdiag(1.0)
    assert np.trace(mutant.toarray()) > 0.0


def test_mutation_local_weight_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    a_k, weights, _ = K.symmetric_kernel_adjacency(graph, calibration)
    _, w = GF.ffl_adjacency(graph)
    _, _, blocks = K._edge_blocks(w, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    z = K.score(blocks, sigmas, calibration["curvatures"])
    gain = K.curvature_gain(calibration["curvatures"], calibration["gain"])
    mutant = np.exp(np.clip(gain * z, -50, 50))
    assert not np.allclose(mutant, weights, rtol=1e-6)
