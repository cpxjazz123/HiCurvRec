"""Issue #972: v40 symmetrised curvature target.

``A_k = out + out^T`` after the v37 directed kernel; the frozen diffusion and SVD
pipeline runs on the symmetric operator.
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
import curvediff_v40 as CD  # noqa: E402
import geokernel_v40_ffl as K  # noqa: E402
import graphffl as GF  # noqa: E402


def _ffl_graph(n: int = 24, seed: int = 7):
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


def _calibration(n, *, gain=K.GAIN_FIXED):
    rng = np.random.default_rng(3)
    return {"path": Path("synthetic"), "sha256": "0" * 64,
            "raw": rng.normal(size=(n, CD.RANK)), "valid": np.ones(n, dtype=bool),
            "item_ids": np.arange(n, dtype=np.int64),
            "curvatures": np.asarray(K.CALIBRATION_CURVATURES), "block_scales": np.ones(CD.BLOCKS),
            "content_digest": "synthetic", "gain": gain}


def test_zero_curvature_is_bitwise_equal_to_the_frozen_builder():
    graph = _ffl_graph(); ids = np.arange(graph.shape[0], dtype=np.int64)
    calibration = _calibration(graph.shape[0], gain=0.0)
    calibration["curvatures"] = np.zeros(CD.BLOCKS)
    arrays, identity = K.build_target(graph, ids, calibration=calibration)
    frozen = GF.build_arrays(graph, ids)
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(arrays[key], frozen[key]), key
    assert str(arrays["content_digest"]) == str(frozen["content_digest"])
    assert identity["kernel_weight_all_one"] is True


def test_real_target_is_symmetric_and_restores_spectral_rank():
    identity = json.loads((ROOT / "results/research/issue972/graphffl_geokernel_v40_identity.json").read_text())
    assert identity["valid"] == 7432
    assert identity["motif_edges"] == 136034
    assert identity["asymmetric_edges"] == 0
    assert identity["directed"] is False
    assert identity["kernel_min"] == pytest.approx(0.8203449261891588, rel=0, abs=1e-12)
    assert identity["kernel_q50"] == pytest.approx(0.9498395818616834, rel=0, abs=1e-12)
    assert identity["kernel_max"] == pytest.approx(1.195005428035119, rel=0, abs=1e-12)
    assert identity["kernel_mean"] == pytest.approx(0.9656942057802127, rel=0, abs=1e-12)
    target = np.load(ROOT / "results/research/issue972/graphffl_geokernel_v40_coords.npz", allow_pickle=False)
    values = np.linalg.svd(target["raw"].astype(np.float64), compute_uv=False)
    values = values[values > 0]
    rank = float(values.sum() ** 2 / (values ** 2).sum())
    assert rank == pytest.approx(31.226868619082985, rel=0, abs=1e-9)
    assert rank > 10.0
    assert rank > 31.0  # close to the frozen 31.1008


def test_symmetric_operator_is_exactly_symmetric_without_self_loops():
    graph = _ffl_graph(); calibration = _calibration(graph.shape[0])
    a_k, weights, sigmas = K.symmetric_kernel_adjacency(graph, calibration)
    assert (a_k - a_k.T).nnz == 0
    assert np.all(a_k.diagonal() == 0.0)
    assert np.isfinite(a_k.data).all() and np.all(a_k.data > 0)
    assert a_k.nnz % 2 == 0
    assert len(weights) == GF.ffl_adjacency(graph)[1].nnz


def test_zero_weight_equivalence_is_the_frozen_motif_adjacency():
    graph = _ffl_graph(); calibration = _calibration(graph.shape[0], gain=0.0)
    calibration["curvatures"] = np.zeros(CD.BLOCKS)
    a_k, weights, _ = K.symmetric_kernel_adjacency(graph, calibration)
    a, _ = GF.ffl_adjacency(graph)
    assert np.all(weights == 1.0)
    assert np.array_equal(a_k.toarray(), a.toarray())


def test_same_degree_topology_is_distinguished_by_direction():
    n = 3
    transitive = sparse.csr_matrix((np.ones(3), (np.array([0, 1, 0]), np.array([1, 2, 2]))), shape=(n, n))
    cycle = sparse.csr_matrix((np.ones(3), (np.array([0, 1, 2]), np.array([1, 2, 0]))), shape=(n, n))
    assert np.array_equal(np.asarray((transitive + transitive.T).sum(axis=1)).ravel(),
                          np.asarray((cycle + cycle.T).sum(axis=1)).ravel())
    calibration = _calibration(n)
    a_transitive = K.symmetric_kernel_adjacency(transitive, calibration)[0]
    a_cycle = K.symmetric_kernel_adjacency(cycle, calibration)[0]
    assert a_transitive.nnz > 0
    assert a_cycle.nnz == 0


def test_block_distance_is_gradient_correct_at_zero_curvature():
    torch.manual_seed(0)
    yu = torch.randn(16, CD.BLOCK_DIM, dtype=torch.float64, requires_grad=True)
    yv = torch.randn(16, CD.BLOCK_DIM, dtype=torch.float64)
    c = torch.zeros((), dtype=torch.float64, requires_grad=True)
    distance = CD.block_distance(yu, yv, c, torch.ones((), dtype=torch.float64))
    assert torch.isfinite(distance).all()
    assert torch.allclose(distance, torch.linalg.vector_norm(yu - yv, dim=-1), atol=1e-6, rtol=0.0)
    distance.sum().backward()
    assert yu.grad is not None and float(yu.grad.abs().sum()) > 0.0
    assert c.grad is not None and float(c.grad.abs().sum()) > 0.0


def test_model_files_are_byte_identical_to_the_copy_source():
    source = ROOT / "stage2_RQ-VAE/graphcoord/TIGER_2018_graphffl_rq"
    for rel in ("model/__init__.py", "model/layers.py", "model/model.py", "model/utils.py",
                "graphffl.py", "graphcoord.py", "graphcoord_reference.py"):
        assert (TREE / rel).read_bytes() == (source / rel).read_bytes(), rel
