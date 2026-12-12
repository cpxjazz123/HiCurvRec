"""Issue #1114: node curvature adaptive lazy diffusion, fixed graph."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1114/target/motif_recip_curvtime_coords.npz"
IDENTITY = ROOT / "results/research/issue1114/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import curvtime as C  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _small_graph() -> sparse.csr_matrix:
    # Two triangles connected by a bridge: bridge has negative curvature.
    a = np.zeros((6, 6), dtype=np.float64)
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)):
        a[i, j] = a[j, i] = 1.0
    return sparse.csr_matrix(a)


def test_known_triangle_and_bridge_curvature_signs():
    tri = sparse.csr_matrix(np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.float64))
    r = C.edge_curvatures(tri)
    assert np.allclose(r["edge_curvatures"], 0.5)
    bridge = C.edge_curvatures(_small_graph())
    # edge order is upper-triangular (0,1),(0,2),(1,2),(2,3),...
    assert bridge["edge_curvatures"][3] < 0.0
    assert np.any(bridge["edge_curvatures"] > 0.0)


def test_original_graph_is_not_mutated_and_operator_is_valid():
    graph = _small_graph()
    before = graph.copy()
    r = C.edge_curvatures(graph)
    assert np.array_equal(graph.data, before.data)
    assert np.array_equal(graph.indices, before.indices)
    assert np.array_equal(graph.indptr, before.indptr)
    op = C.lazy_operator(r["adjacency"], r["node_curvatures"], r["mean_abs_edge_curvature"])
    assert np.allclose(np.asarray(op["P_kappa"].sum(axis=1)).ravel(), 1.0)
    assert np.array_equal(op["A_kappa"].toarray(), op["A_kappa"].toarray().T)
    assert np.all(op["A_kappa"].diagonal() == 0.0)
    assert op["A_kappa"].nnz > 0
    assert np.all(op["alpha"] > 0.0) and np.all(op["alpha"] <= 1.0)


def test_zero_curvature_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = C.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key
        assert identity["content_digest"] == str(np.asarray(phase["content_digest"]).item())


def test_committed_target_identity_and_scale():
    identity = json.loads(IDENTITY.read_text())
    assert _sha(TARGET) == identity["target_sha256"]
    with np.load(TARGET, allow_pickle=False) as data:
        assert str(np.asarray(data["content_digest"]).item()) == identity["target_digest"]
        assert data["coords"].shape == (9922, 32)
        assert int(np.asarray(data["valid"]).sum()) == 2052
        assert identity["gate"] == "curvature_lazy_operator"
        assert identity["edges"] > 0
        assert identity["mean_abs_edge_curvature"] > 0.0


def test_target_and_mechanism_boundaries():
    import train_rqvae as trainer

    assert Path(trainer.MOTIF_TARGET) == TARGET
    assert Path(trainer.MOTIF_IDENTITY) == IDENTITY
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name
    identity = json.loads(IDENTITY.read_text())
    assert identity["valid"] == 2052


def test_source_scan_has_no_wk_or_graph_construction_components():
    text = (TREE / "curvtime.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    # Original graph edges are never multiplied by a curvature kernel.
    assert "A_ij" not in text
