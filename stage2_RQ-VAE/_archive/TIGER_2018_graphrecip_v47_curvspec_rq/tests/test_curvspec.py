"""Issue #1116: curvature spectral low-pass on the fixed graph operator."""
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
TARGET = ROOT / "results/research/issue1116/target/motif_recip_curvspec_coords.npz"
IDENTITY = ROOT / "results/research/issue1116/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import curvspec as C  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_spectral_filter_zero_and_positive():
    s = np.array([2.0, 1.0, 0.5])
    g0 = C.spectral_filter(s, 0.0)
    assert np.array_equal(g0, np.ones(3))
    g = C.spectral_filter(s, 0.342877)
    assert np.all(g > 0) and np.all(np.isfinite(g))
    assert np.all(g <= 1.0)


def test_zero_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = C.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key
        assert identity["content_digest"] == str(np.asarray(phase["content_digest"]).item())


def test_small_graph_mutation_does_not_change_adjacency():
    a = np.zeros((6, 6), dtype=np.float64)
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (2, 3)):
        a[i, j] = a[j, i] = 1.0
    graph = sparse.csr_matrix(a)
    before = graph.copy()
    cal = C.edge_curvatures(graph)
    assert cal["mean_abs_edge_curvature"] > 0.0
    assert np.any(cal["edge_curvatures"] < 0.0)
    assert np.array_equal(graph.data, before.data)
    assert np.array_equal(graph.indices, before.indices)
    assert np.array_equal(graph.indptr, before.indptr)


def test_committed_target_identity():
    from graphcoord import GraphTarget

    identity = json.loads(IDENTITY.read_text())
    target = GraphTarget(TARGET)
    assert target.seed == 42 and target.rank == 32 and int(target.valid.sum()) == 2052
    assert identity["gate"] == "curvature_spectral_lowpass"
    assert _sha(TARGET) == identity["target_sha256"]
    with np.load(TARGET, allow_pickle=False) as data:
        assert str(np.asarray(data["content_digest"]).item()) == identity["target_digest"]
        assert data["coords"].shape == (9922, 32)
        assert int(np.asarray(data["valid"]).sum()) == 2052
        assert identity["mean_abs_edge_curvature"] > 0.0
        assert 0.0 < identity["filter_min"] <= identity["filter_max"] <= 1.0
        assert identity["sigma_max"] > 0.0


def test_target_and_model_boundaries():
    import train_rqvae as trainer

    assert Path(trainer.MOTIF_TARGET) == TARGET
    assert Path(trainer.MOTIF_IDENTITY) == IDENTITY
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name


def test_source_scan_has_no_wk_or_graph_construction():
    text = (TREE / "curvspec.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    assert "A_ij" not in text
