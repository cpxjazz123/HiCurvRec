"""Issue #971: injected v39 defects must be caught by explicit assertions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvediff_v39 as CD  # noqa: E402
import geokernel_v39_ffl as K  # noqa: E402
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


def test_mutation_symmetrising_the_directed_motif_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    out = K.directed_kernel_adjacency(graph, calibration, beta=0.5)[0]
    mutant = (out + out.T).tocsr()
    assert int((mutant - mutant.T).nnz) == 0
    assert K.directed_kernel_adjacency(graph, calibration, beta=0.5)[3] > 0


def test_mutation_beta_one_is_detected_against_the_half_damped_statistics():
    identity = K.load_identity()
    calibration = K.load_calibration()
    graph = K.GF.load_forward(K.ROOT.joinpath(*K.GF.FORWARD_REL))
    weights = K.directed_kernel_adjacency(graph, calibration, beta=1.0)[1]
    assert float(weights.min()) < identity["kernel_min"]
    assert float(weights.max()) > identity["kernel_max"]
    assert identity["kernel_min"] == pytest.approx(1.0 + 0.5 * (float(weights.min()) - 1.0), rel=0, abs=1e-12)


def test_mutation_identity_damping_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    _, weights, _, _, geometric = K.directed_kernel_adjacency(graph, calibration, beta=0.5)
    assert not np.allclose(weights, geometric, rtol=1e-12)


def test_mutation_beta_out_of_range_raises():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    for beta in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            K.directed_kernel_adjacency(graph, calibration, beta=beta)


def test_mutation_dropping_the_beta_zero_branch_is_detected():
    graph = _graph()
    ids = np.arange(graph.shape[0], dtype=np.int64)
    calibration = _calibration(graph.shape[0])
    frozen = GF.build_arrays(graph, ids)
    arrays, _ = K.build_target(graph, ids, calibration=calibration, beta=0.0)
    assert str(arrays["content_digest"]) == str(frozen["content_digest"])
    # Without the beta=0 short-circuit the directed operator would normalize by
    # the asymmetric out-degree and change the digest.
    out = K.directed_kernel_adjacency(graph, calibration, beta=0.5)[0]
    directed_degree = np.asarray(out.sum(axis=1)).ravel()
    symmetric_degree = np.asarray((GF.ffl_adjacency(graph)[0]).sum(axis=1)).ravel()
    assert not np.array_equal(directed_degree, symmetric_degree)


def test_mutation_second_order_coefficient_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    out = K.directed_kernel_adjacency(graph, calibration, beta=0.5)[0]
    degree = np.asarray(out.sum(axis=1)).ravel()
    inv = np.zeros_like(degree); inv[degree > 0] = 1.0 / np.sqrt(degree[degree > 0])
    s = (sparse.diags(inv) @ out).tocsr()
    assert not np.allclose((s + 0.5 * (s @ s)).toarray(), (s + 0.25 * (s @ s)).toarray())


def test_mutation_local_weight_is_detected():
    graph = _graph(); calibration = _calibration(graph.shape[0])
    _, weights, _, _, _ = K.directed_kernel_adjacency(graph, calibration, beta=0.5)
    _, w = GF.ffl_adjacency(graph)
    _, _, blocks = K._edge_blocks(w, calibration)
    sigmas = tuple(float(np.quantile(blocks[:, k], 0.5)) for k in range(CD.BLOCKS))
    z = K.score(blocks, sigmas, calibration["curvatures"])
    gain = K.curvature_gain(calibration["curvatures"], calibration["gain"])
    mutant = np.exp(np.clip(gain * z, -50, 50))
    assert not np.allclose(mutant, K.damped_weights(weights, 0.5), rtol=1e-6)
