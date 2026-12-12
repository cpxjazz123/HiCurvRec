"""Issue #1123: component-wise heat kernel with active zero-mode mean."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1123/target/motif_recip_compheat_coords.npz"
IDENTITY = ROOT / "results/research/issue1123/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import compheat as CH  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _setup():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    cal = CH.edge_curvatures(graph)
    degree = np.asarray(cal["degree"], dtype=np.int64)
    valid = degree > 0
    av = cal["adjacency"][valid][:, valid]
    ncomp, labels = connected_components(av, directed=False)
    l, _, _ = CH.symmetric_normalized_laplacian(av)
    with np.load(PHASE1, allow_pickle=False) as phase:
        z = np.asarray(phase["coords"], dtype=np.float64)[valid]
        assert np.array_equal(np.asarray(phase["valid"], dtype=bool), valid)
    full_labels = np.full(cal["adjacency"].shape[0], -1, dtype=np.int64)
    full_labels[np.flatnonzero(valid)] = labels
    return cal, valid, av, ncomp, labels, l, z, full_labels


def test_components_and_beta_range():
    cal, valid, _, ncomp, labels, _, _, full_labels = _setup()
    assert ncomp == 235
    assert int(np.bincount(labels).sum()) == 2052
    betas = CH.component_betas(cal, labels, full_labels, ncomp)
    assert betas.shape == (235,)
    assert np.all(np.isfinite(betas))
    assert np.all(betas >= 0.0) and np.all(betas < 1.0)
    assert int((betas == 0).sum()) == 223
    assert float(betas.max()) > 0.3
    assert float(betas.mean()) == 0.009073980706323453


def test_every_component_heat_is_symmetric_psd_and_finite():
    cal, valid, _, ncomp, labels, l, z, _ = _setup()
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        _, h, values = CH.component_heat(l[idx][:, idx], z[idx], t)
        assert h.shape == (idx.size, idx.size)
        assert np.allclose(h, h.T, atol=1e-10)
        assert np.all(np.isfinite(h)) and np.all(np.isfinite(values))
        assert np.linalg.eigvalsh(h).min() >= -1e-10
        assert np.max(np.abs(h @ z[idx] - CH.component_heat(l[idx][:, idx], z[idx], t)[0])) <= 1e-9


def test_zero_beta_is_active_component_mean():
    cal, valid, _, ncomp, labels, l, z, _ = _setup()
    t = float(np.exp(-cal["mean_abs_edge_curvature"]))
    out, blocks = CH.compose_target(labels, z, l, t, np.zeros(ncomp))
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        mean = z[idx].mean(axis=0)
        assert np.allclose(out[idx], mean[None, :], atol=1e-12)
        assert np.allclose(blocks["mu"][c], mean, atol=1e-12)


def test_zero_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = CH.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    assert identity["zero_mode_mean_active"] is True
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key


def test_target_identity_boundaries_and_wiring():
    import train_rqvae as trainer

    identity = json.loads(IDENTITY.read_text())
    assert identity["components"] == 235
    assert identity["beta_min"] == 0.0 and 0.0 < identity["beta_max"] < 1.0
    assert identity["zero_mode_mean_active"] is True
    assert _sha(TARGET) == identity["target_sha256"]
    assert Path(trainer.MOTIF_TARGET) == TARGET
    with np.load(TARGET, allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float64)
        assert coords.shape == (9922, 32)
        assert int(np.asarray(data["valid"]).sum()) == 2052
        assert np.linalg.matrix_rank(coords[np.asarray(data["valid"]).astype(bool)]) == 32
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name
    assert identity["graph_sha256"] == "21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b"


def test_source_scan_has_no_wk_or_graph_construction():
    text = (TREE / "compheat.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    assert "A_ij" not in text
