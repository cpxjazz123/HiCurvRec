"""Issue #1121: zero/nonzero curvature heat-kernel checks."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1121/target/motif_recip_nonzeroheat_coords.npz"
IDENTITY = ROOT / "results/research/issue1121/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import nonzero_heat as NH  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _valid_laplacian():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    a = GR.reciprocal_adjacency(graph)
    deg = np.asarray(a.sum(1)).ravel()
    valid = deg > 0
    l, _, _ = NH.symmetric_normalized_laplacian(a[valid][:, valid])
    return l, valid


def test_zero_modes_have_unit_weight_and_nonzero_modes_are_filtered():
    l, _ = _valid_laplacian()
    values, vectors, weights, zero = NH.spectrum(l, np.exp(-0.34287735595967994))
    assert int(zero.sum()) == 235
    assert int((~zero).sum()) == 1817
    assert np.array_equal(weights[zero], np.ones(int(zero.sum())))
    assert np.all(np.isfinite(weights[~zero]))
    assert np.all(weights[~zero] > 0)
    assert np.all(weights[~zero] < 1.0)
    assert np.all(values[~zero] > NH.ZERO_TOL)
    assert np.max(np.abs(values[zero])) <= NH.ZERO_TOL
    h = (vectors * weights[None, :]) @ vectors.T
    assert np.allclose(h, h.T, atol=1e-12)
    assert np.linalg.eigvalsh(h).min() >= -1e-10


def test_heat_time_changes_nonzero_part_but_not_zero_modes():
    l, _ = _valid_laplacian()
    _, _, w1, zero1 = NH.spectrum(l, 0.7097252497948912)
    _, _, w2, zero2 = NH.spectrum(l, 1.0)
    assert np.array_equal(zero1, zero2)
    assert np.array_equal(w1[zero1], w2[zero2])
    assert np.max(np.abs(w1[~zero1] - w2[~zero2])) > 1e-3


def test_zero_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = NH.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key


def test_target_identity_boundaries_and_wiring():
    import train_rqvae as trainer

    identity = json.loads(IDENTITY.read_text())
    assert identity["zero_modes"] == 235
    assert identity["nonzero_modes"] == 1817
    assert identity["selected_nonzero"] == 64
    assert identity["zero_weight_min"] == 1.0 and identity["zero_weight_max"] == 1.0
    assert _sha(TARGET) == identity["target_sha256"]
    assert Path(trainer.MOTIF_TARGET) == TARGET
    with np.load(TARGET, allow_pickle=False) as data:
        assert data["coords"].shape == (9922, 32)
        assert int(np.asarray(data["valid"]).sum()) == 2052
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name


def test_source_scan_has_no_wk_or_graph_construction():
    text = (TREE / "nonzero_heat.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    assert "A_ij" not in text
