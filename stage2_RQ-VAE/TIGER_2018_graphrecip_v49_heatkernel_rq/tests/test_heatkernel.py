"""Issue #1120: code-level checks for the fixed-Laplacian heat operator."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
BASE = ROOT / "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq"
TARGET = ROOT / "results/research/issue1120/target/motif_recip_heatkernel_coords.npz"
IDENTITY = ROOT / "results/research/issue1120/target/target_identity.json"
PHASE1 = ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz"
sys.path.insert(0, str(TREE))

import heatkernel as H  # noqa: E402
import graphrecip as GR  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_heat_kernel_is_psd_symmetric_and_finite():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    a = GR.reciprocal_adjacency(graph)
    deg = np.asarray(a.sum(1)).ravel()
    valid = deg > 0
    l, _, _ = H.symmetric_normalized_laplacian(a[valid][:, valid])
    values, vectors, weights = H.heat_kernel(l, np.exp(-0.342877), 8)
    assert np.all(np.isfinite(values))
    assert np.all(weights > 0) and np.all(np.isfinite(weights))
    h = (vectors * weights[None, :]) @ vectors.T
    assert np.allclose(h, h.T, atol=1e-12)
    assert np.linalg.eigvalsh(h).min() >= -1e-10


def test_zero_gate_is_bitwise_phase1():
    graph = GR.load_forward(ROOT / "assets/behavior_graph_2018/forward.npz")
    ids = np.asarray(np.load(ROOT / "assets/behavior_graph_2018/item_ids.npy", allow_pickle=False), dtype=np.int64)
    arrays, identity = H.build_target(graph, ids, zero_gate=True)
    assert identity["gate"] == "zero_curvature_phase1"
    with np.load(PHASE1, allow_pickle=False) as phase:
        for key in phase.files:
            assert np.array_equal(np.asarray(arrays[key]), np.asarray(phase[key])), key


def test_committed_target_and_model_boundaries():
    import train_rqvae as trainer

    identity = json.loads(IDENTITY.read_text())
    assert _sha(TARGET) == identity["target_sha256"]
    assert Path(trainer.MOTIF_TARGET) == TARGET
    with np.load(TARGET, allow_pickle=False) as data:
        assert data["coords"].shape == (9922, 32)
        assert int(np.asarray(data["valid"]).sum()) == 2052
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    for name in ("model.py", "utils.py", "__init__.py", "layers.py"):
        assert _sha(TREE / "model" / name) == _sha(BASE / "model" / name), name


def test_source_scan_has_no_wk_or_graph_construction():
    text = (TREE / "heatkernel.py").read_text()
    for token in ("uniongraph", "geokernel", "edge_weight", "W ⊙ K", "l1_prior", "capacity"):
        assert token not in text, token
    assert "A_ij" not in text
