"""Issue #971: v39 directed kernel with strength damping K_eff = 1 + beta*(K_geo-1)."""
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
import curvediff_v39 as CD  # noqa: E402
import geokernel_v39_ffl as K  # noqa: E402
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


def test_zero_curvature_and_beta_zero_are_bitwise_frozen():
    graph = _ffl_graph(); ids = np.arange(graph.shape[0], dtype=np.int64)
    frozen = GF.build_arrays(graph, ids)
    for kwargs in ({"gain": 0.0, "beta": 0.5}, {"gain": K.GAIN_FIXED, "beta": 0.0}):
        calibration = _calibration(graph.shape[0], gain=kwargs["gain"])
        if kwargs["gain"] == 0.0:
            calibration["curvatures"] = np.zeros(CD.BLOCKS)
        arrays, identity = K.build_target(graph, ids, calibration=calibration, beta=kwargs["beta"])
        for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
            assert np.array_equal(arrays[key], frozen[key]), (kwargs, key)
        assert str(arrays["content_digest"]) == str(frozen["content_digest"])
        assert identity["kernel_weight_all_one"] is True


def test_real_target_statistics_and_spectral_rank_are_recorded():
    identity = json.loads((ROOT / "results/research/issue971/graphffl_geokernel_v39_identity.json").read_text())
    assert identity["valid"] == 6883
    assert identity["motif_edges"] == 71310
    assert identity["beta"] == 0.5
    assert identity["gain"] == pytest.approx(0.19803038547465807, rel=0, abs=1e-15)
    assert identity["kernel_min"] == pytest.approx(0.9101724630945793, rel=0, abs=1e-12)
    assert identity["kernel_q50"] == pytest.approx(0.9749197909308417, rel=0, abs=1e-12)
    assert identity["kernel_max"] == pytest.approx(1.0975027140175595, rel=0, abs=1e-12)
    assert identity["kernel_mean"] == pytest.approx(0.9828471028901065, rel=0, abs=1e-12)
    assert identity["damped_share"] == pytest.approx(0.5893703547889496, rel=0, abs=1e-9)
    assert identity["kernel_undamped_min"] == pytest.approx(0.8203449261891588, rel=0, abs=1e-12)
    target = np.load(ROOT / "results/research/issue971/graphffl_geokernel_v39_coords.npz", allow_pickle=False)
    raw = target["raw"].astype(np.float64)
    values = np.linalg.svd(raw, compute_uv=False)
    values = values[values > 0]
    rank = float(values.sum() ** 2 / (values ** 2).sum())
    assert rank == pytest.approx(4.23254409064673, rel=0, abs=1e-9)
    # The damping hypothesis requires rank > v37's 4.2402533; the recorded value is below it.
    assert rank < 4.240253346302413
    assert len(np.unique(target["valid"])) == 2


def test_beta_one_reproduces_the_v37_kernel_statistics():
    calibration = K.load_calibration()
    graph = K.GF.load_forward(K.ROOT.joinpath(*K.GF.FORWARD_REL))
    _, weights, _, _, geometric = K.directed_kernel_adjacency(graph, calibration, beta=1.0)
    v37 = json.loads((ROOT / "results/research/issue962/graphffl_geokernel_v37_identity.json").read_text())
    assert float(weights.min()) == pytest.approx(v37["kernel_min"], rel=0, abs=1e-12)
    assert float(np.quantile(weights, 0.5)) == pytest.approx(v37["kernel_q50"], rel=0, abs=1e-12)
    assert float(weights.max()) == pytest.approx(v37["kernel_max"], rel=0, abs=1e-12)
    assert float(weights.mean()) == pytest.approx(v37["kernel_mean"], rel=0, abs=1e-12)
    assert np.array_equal(weights, geometric)


def test_beta_is_monotone_and_bounded():
    calibration = K.load_calibration()
    graph = K.GF.load_forward(K.ROOT.joinpath(*K.GF.FORWARD_REL))
    zero = K.directed_kernel_adjacency(graph, calibration, beta=0.0)
    half = K.directed_kernel_adjacency(graph, calibration, beta=0.5)
    full = K.directed_kernel_adjacency(graph, calibration, beta=1.0)
    assert np.all(zero[1] == 1.0)
    delta_half = np.abs(half[1] - 1.0)
    delta_full = np.abs(full[1] - 1.0)
    assert np.all(delta_half <= delta_full + 1e-15)
    assert np.all(half[1] > 0) and np.isfinite(half[1]).all()
    with pytest.raises(ValueError):
        K.directed_kernel_adjacency(graph, calibration, beta=1.5)
    with pytest.raises(ValueError):
        K.directed_kernel_adjacency(graph, calibration, beta=-0.1)


def test_directed_operator_keeps_asymmetry_and_stored_order():
    graph = _ffl_graph(); calibration = _calibration(graph.shape[0])
    _, w = GF.ffl_adjacency(graph)
    out, weights, _, asym, _ = K.directed_kernel_adjacency(graph, calibration, beta=0.5)
    assert np.all(out.diagonal() == 0.0)
    assert asym == int((out - out.T).nnz) and asym > 0
    assert np.array_equal(out.indptr, w.indptr) and np.array_equal(out.indices, w.indices)
    if out.nnz == w.nnz:
        assert np.allclose(out.data, w.data * weights, rtol=0, atol=0)


def test_same_degree_topology_is_distinguished_by_direction():
    n = 3
    transitive = sparse.csr_matrix((np.ones(3), (np.array([0, 1, 0]), np.array([1, 2, 2]))), shape=(n, n))
    cycle = sparse.csr_matrix((np.ones(3), (np.array([0, 1, 2]), np.array([1, 2, 0]))), shape=(n, n))
    assert np.array_equal(np.asarray((transitive + transitive.T).sum(axis=1)).ravel(),
                          np.asarray((cycle + cycle.T).sum(axis=1)).ravel())
    calibration = _calibration(n)
    out_a = K.directed_kernel_adjacency(transitive, calibration, beta=0.5)
    out_b = K.directed_kernel_adjacency(cycle, calibration, beta=0.5)
    assert out_a[0].nnz > 0 and out_a[3] > 0
    assert out_b[0].nnz == 0 and out_b[3] == 0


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
