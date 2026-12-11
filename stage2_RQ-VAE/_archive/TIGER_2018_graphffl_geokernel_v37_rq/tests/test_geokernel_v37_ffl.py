"""Issue #962: K_geo v37 on the directed ffl motif.

Checks the zero-curvature degeneracy, the directed-operator invariants, the stored
CSR order rule, the kernel bounds and the alignment with the v23 ffl reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import curvediff_v37 as CD  # noqa: E402
import geokernel_v37_ffl as K  # noqa: E402
import graphffl as GF  # noqa: E402


def _ffl_graph(n: int = 24, seed: int = 7):
    """Directed graph carrying several transitive triangles plus extra edges."""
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


def _calibration(n: int, *, gain: float = 0.19803038547465807):
    rng = np.random.default_rng(3)
    return {
        "path": Path("synthetic"), "sha256": "0" * 64,
        "raw": rng.normal(size=(n, CD.RANK)),
        "valid": np.ones(n, dtype=bool),
        "item_ids": np.arange(n, dtype=np.int64),
        "curvatures": np.asarray(K.CALIBRATION_CURVATURES, dtype=np.float64),
        "block_scales": np.ones(CD.BLOCKS, dtype=np.float64),
        "content_digest": "synthetic", "gain": gain,
    }


def test_zero_curvature_is_bitwise_equal_to_the_frozen_builder():
    graph = _ffl_graph()
    ids = np.arange(graph.shape[0], dtype=np.int64)
    calibration = _calibration(graph.shape[0], gain=0.0)
    calibration["curvatures"] = np.zeros(CD.BLOCKS, dtype=np.float64)
    arrays, identity = K.build_target(graph, ids, calibration=calibration)
    frozen = GF.build_arrays(graph, ids)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(arrays[key], frozen[key]), key
    assert str(arrays["content_digest"]) == str(frozen["content_digest"])
    assert identity["kernel_weight_all_one"] is True
    assert identity["gain"] == 0.0


def test_real_target_matches_the_v23_ffl_shape():
    identity = json.loads((ROOT / "results/research/issue962/graphffl_geokernel_v37_identity.json").read_text())
    assert identity["valid"] == 6883
    assert identity["motif_edges"] == 71310
    assert identity["asymmetric_edges"] > 0
    assert identity["kernel_min"] == pytest.approx(0.8203449261891588, rel=0, abs=1e-12)
    assert identity["kernel_max"] == pytest.approx(1.195005428035119, rel=0, abs=1e-12)
    assert identity["kernel_mean"] == pytest.approx(0.9656942057802127, rel=0, abs=1e-12)
    assert identity["enhanced_share"] == pytest.approx(0.41062964521105033, rel=0, abs=1e-9)
    assert identity["abs_weight_effective"] == pytest.approx(0.0, abs=1e-15)
    assert identity["norm_weight_effective"] == pytest.approx(0.5, abs=1e-15)
    assert identity["local_weight_effective"] == pytest.approx(1.0, abs=1e-15)
    assert identity["asymmetry"] == pytest.approx(0.0, abs=1e-15)
    assert identity["score_transition"] == pytest.approx(1.0, abs=1e-15)


def test_target_procrustes_against_the_v23_reference_is_below_0_05():
    reference = ROOT / "results/research/issue846/graphffl_geokernel_v23_coords.npz"
    current = ROOT / "results/research/issue962/graphffl_geokernel_v37_coords.npz"
    a = np.load(current, allow_pickle=False)
    b = np.load(reference, allow_pickle=False)
    assert np.array_equal(a["valid"], b["valid"])
    mask = a["valid"].astype(bool)
    left = a["coords"][mask].astype(np.float64)
    right = b["coords"][mask].astype(np.float64)
    u, _, vt = np.linalg.svd(right.T @ left)
    aligned = right @ (u @ vt)
    residual = float(np.linalg.norm(aligned - left) / np.linalg.norm(left))
    assert residual < 0.05, residual
    # Same directed operator statistics as v23.
    assert int(a["valid"].sum()) == int(b["valid"].sum())


def test_kernel_is_positive_bounded_and_deterministic():
    graph = _ffl_graph()
    calibration = _calibration(graph.shape[0])
    first, weights_a, sigmas_a, asym_a = K.directed_kernel_adjacency(graph, calibration)
    second, weights_b, sigmas_b, asym_b = K.directed_kernel_adjacency(graph, calibration)
    assert np.isfinite(weights_a).all() and np.all(weights_a > 0)
    assert weights_a.max() < np.exp(1.0) and weights_a.min() > np.exp(-1.0)
    assert np.array_equal(first.data, second.data)
    assert np.array_equal(weights_a, weights_b) and sigmas_a == sigmas_b and asym_a == asym_b
    assert first.nnz > 0


def test_directed_operator_keeps_asymmetry_and_drops_self_loops():
    graph = _ffl_graph()
    calibration = _calibration(graph.shape[0])
    _, w = GF.ffl_adjacency(graph)
    out, weights, sigmas, asym = K.directed_kernel_adjacency(graph, calibration)
    assert np.all(out.diagonal() == 0.0)
    assert asym == int((out - out.T).nnz)
    assert asym > 0
    assert not np.array_equal(out.data, out.T.tocsr().data)
    # Stored-order rule: only the data are multiplied; the structure is untouched.
    assert np.array_equal(out.indptr, w.indptr) and np.array_equal(out.indices, w.indices)
    if out.nnz == w.nnz:
        assert np.allclose(out.data, w.data * weights, rtol=0, atol=0)


def test_zero_weight_is_exactly_the_frozen_adjacency():
    graph = _ffl_graph()
    calibration = _calibration(graph.shape[0], gain=0.0)
    calibration["curvatures"] = np.zeros(CD.BLOCKS, dtype=np.float64)
    _, w = GF.ffl_adjacency(graph)
    out, weights, _, asym = K.directed_kernel_adjacency(graph, calibration)
    assert np.all(weights == 1.0)
    assert np.array_equal(out.data, w.data)
    assert asym == int((w - w.T).nnz)


def test_same_degree_topology_is_distinguished_by_direction():
    # Transitive triangle and directed 3-cycle: identical undirected degrees (2 each),
    # different direction, so only the transitive orientation carries an FFL motif.
    n = 3
    rows = np.array([0, 1, 0], dtype=np.int64)
    cols = np.array([1, 2, 2], dtype=np.int64)
    transitive = sparse.csr_matrix((np.ones(3), (rows, cols)), shape=(n, n))
    cycle_rows = np.array([0, 1, 2], dtype=np.int64)
    cycle_cols = np.array([1, 2, 0], dtype=np.int64)
    cycle = sparse.csr_matrix((np.ones(3), (cycle_rows, cycle_cols)), shape=(n, n))
    degree_a = np.asarray((transitive + transitive.T).sum(axis=1)).ravel()
    degree_b = np.asarray((cycle + cycle.T).sum(axis=1)).ravel()
    assert np.array_equal(degree_a, degree_b)
    calibration = _calibration(n)
    out_a, _, _, asym_a = K.directed_kernel_adjacency(transitive, calibration)
    out_b, _, _, asym_b = K.directed_kernel_adjacency(cycle, calibration)
    assert out_a.nnz > 0 and asym_a > 0
    assert out_b.nnz == 0 and asym_b == 0


def test_block_distance_is_gradient_correct_at_zero_curvature():
    torch.manual_seed(0)
    yu = torch.randn(16, CD.BLOCK_DIM, dtype=torch.float64, requires_grad=True)
    yv = torch.randn(16, CD.BLOCK_DIM, dtype=torch.float64)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    scale = torch.ones((), dtype=torch.float64)
    distance = CD.block_distance(yu, yv, c, scale)
    assert torch.isfinite(distance).all()
    euclid = torch.linalg.vector_norm(yu - yv, dim=-1)
    assert torch.allclose(distance, euclid, atol=1e-6, rtol=0.0)
    distance.sum().backward()
    assert yu.grad is not None and float(yu.grad.abs().sum()) > 0.0
    assert c.grad is not None and float(c.grad.abs().sum()) > 0.0


def test_score_transition_is_continuous_in_the_curvature_scale():
    base = np.asarray(K.CALIBRATION_CURVATURES, dtype=np.float64)
    values = [K.score_transition(base * s) for s in (1.0, 1.0 + 1e-6, 1.0 - 1e-6)]
    assert abs(values[0] - values[1]) < 1e-4
    assert abs(values[0] - values[2]) < 1e-4
    assert K.score_transition(np.zeros(CD.BLOCKS)) == 0.0
