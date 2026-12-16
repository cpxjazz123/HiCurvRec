"""Issue #1118: signed per-mode curvature spectral filtering."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1118/target/motif_recip_modesigned_coords.npz"
IDENTITY = ROOT / "results/research/issue1118/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import modesigned as M  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_known_two_mode_signed_average_and_gain():
    u = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, -1.0], [1.0, -1.0]])
    edges = np.array([[0, 1], [2, 3]], dtype=np.int64)
    kappa = np.array([1.0, 1.0])
    kk = M.mode_curvatures(u, edges, kappa)
    assert kk.shape == (2,)
    assert kk[0] > 0
    g = M.mode_gain(np.array([-1.0, 1.0]), 1.0)
    assert g[0] > 1.0 and g[1] < 1.0
    assert np.all(g > 0) and np.all(np.isfinite(g))


def test_zero_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = M.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key
        assert identity["content_digest"] == str(np.asarray(phase["content_digest"]).item())


def test_small_graph_adjacency_is_not_mutated():
    a = np.zeros((6, 6), dtype=np.float64)
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)):
        a[i, j] = a[j, i] = 1.0
    graph = sparse.csr_matrix(a)
    before = graph.copy()
    cal = M.edge_curvatures(graph)
    assert cal["mean_abs_edge_curvature"] > 0.0
    assert np.any(cal["edge_curvatures"] < 0.0)
    assert np.array_equal(graph.data, before.data)
    assert np.array_equal(graph.indices, before.indices)
    assert np.array_equal(graph.indptr, before.indptr)


def test_committed_target_identity_and_graph_target():
    from graphcoord import GraphTarget

    identity = json.loads(IDENTITY.read_text())
    assert identity["gate"] == "signed_per_mode_spectral_filter"
    assert _sha(TARGET) == identity["target_sha256"]
    target = GraphTarget(TARGET)
    assert target.seed == 42 and target.rank == 32 and int(target.valid.sum()) == 2052
    with np.load(TARGET, allow_pickle=False) as data:
        assert str(np.asarray(data["content_digest"]).item()) == identity["target_digest"]
        assert data["coords"].shape == (9922, 32)
        assert int(np.asarray(data["valid"]).sum()) == 2052
    k = np.asarray(identity["kappa_k"], dtype=np.float64)
    assert np.any(k < 0) and np.any(k > 0)
    assert 0.0 < identity["gain_min"] <= identity["gain_max"]
    assert identity["mean_abs_edge_curvature"] > 0.0


def test_target_and_model_boundaries():
    import train_rqvae as trainer

    assert Path(trainer.MOTIF_TARGET) == TARGET
    assert Path(trainer.MOTIF_IDENTITY) == IDENTITY
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name


def test_source_scan_has_no_wk_or_graph_construction():
    text = (TREE / "modesigned.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    assert "A_ij" not in text
