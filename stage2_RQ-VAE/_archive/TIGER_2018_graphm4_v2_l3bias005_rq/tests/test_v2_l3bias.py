"""Issue #1088: m4 v1 frozen g=0, active wrappers, identity and export load."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v2_m4 as GK  # noqa: E402
import v2_l3bias as V1  # noqa: E402
import v26_l1assign as V26  # noqa: E402


def test_g0_is_bitwise_phase1(m4_data):
    g0 = m4_data["g0"]
    assert g0["l1_l2_bitwise_phase1"] is True
    assert np.array_equal(g0["on_coords"], m4_data["coords"])
    assert g0["target_digest"] == g0["frozen_digest"] == m4_data["digest"]
    assert g0["kernel_weight_all_one"] is True
    assert g0["kernel_active"] is False
    assert np.count_nonzero(g0["on_coords"] - m4_data["coords"]) == 0


def test_on_keeps_phase1_target_and_uses_positive_kernel(m4_data):
    on = m4_data["on"]
    assert on["l1_l2_bitwise_phase1"] is True
    assert np.any(on["on_coords"] != m4_data["coords"])
    assert on["kernel_active"] is True
    assert 0.0 < on["kernel_min"] <= 1.0 <= on["kernel_max"]
    assert np.isfinite(on["kernel_min"]) and np.isfinite(on["kernel_max"])
    assert on["target_digest"] != on["frozen_digest"]
    adjacency = on["kernel"]["adjacency"]
    assert (adjacency - adjacency.T).nnz == 0
    assert np.all(adjacency.diagonal() == 0.0)
    assert np.all(on["kernel"]["weights"] > 0.0)


def test_zero_curvature_is_unit_kernel(m4_data):
    calibration = copy.deepcopy(m4_data["cal"])
    calibration["curvatures"] = np.zeros(4, dtype=np.float64)
    off = V1.build_targets(
        m4_data["coords"], m4_data["valid"], m4_data["graph"], m4_data["ids"],
        calibration, phase1_path=ROOT.joinpath(*GK.FROZEN_TARGET_REL), gain=0.1,
    )
    assert off["l1_l2_bitwise_phase1"] is True
    assert np.array_equal(off["on_coords"], m4_data["coords"])
    assert off["target_digest"] == off["frozen_digest"] == m4_data["digest"]
    assert off["kernel_min"] == off["kernel_max"] == 1.0
    assert off["on_identity"]["kernel_active"] is False


def test_gate_value(m4_data):
    assert V1.gate_value(0.0, m4_data["cal"]["curvatures"]) == 0.0
    assert V1.gate_value(0.1, np.zeros(4)) == 0.0
    assert V1.gate_value(0.1, m4_data["cal"]["curvatures"]) == 1.0


def test_l1_gate_leaves_model_bitwise_at_zero(m4_data):
    import train_rqvae as T
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    before = type(model.rq.vq_layers[0]).__name__
    signal = V26.install(
        model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"],
        strength=0.0, graph=graph,
    )
    assert signal["enabled"] is False
    assert type(model.rq.vq_layers[0]).__name__ == before


def test_l1_l3_are_active_at_gate_one(m4_data):
    import train_rqvae as T
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    l1 = V26.install(
        model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"],
        strength=0.1, graph=graph,
    )
    assert l1["enabled"] is True
    assert type(model.rq.vq_layers[0]).__name__ == "L1GraphBiasVQ"
    assert type(model.rq.vq_layers[1]).__name__ == "VQLayer"
    l3 = V1.install_l3_bias(
        model, m4_data["on"]["on_coords"], m4_data["on"]["on_valid"], strength=0.05
    )
    assert l3["enabled"] is True
    assert type(model.rq.vq_layers[1]).__name__ == "VQLayer"
    assert type(model.rq.vq_layers[2]).__name__ == "L3CurvatureBiasVQ"
    assert "context" not in model.state_dict()


def test_l3_bias_is_gated_off(m4_data):
    import train_rqvae as T
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    before = type(model.rq.vq_layers[2]).__name__
    out = V1.install_l3_bias(model, m4_data["on"]["on_coords"], m4_data["on"]["on_valid"], strength=0.0)
    assert out["enabled"] is False
    assert type(model.rq.vq_layers[2]).__name__ == before


def test_context_is_finite_and_valid(m4_data):
    ctx, valid = V1.context_from_kernel(
        m4_data["on"]["on_coords"], m4_data["on"]["kernel"], m4_data["on"]["on_valid"]
    )
    assert np.isfinite(ctx).all()
    assert valid.shape == m4_data["valid"].shape
    assert int(valid.sum()) > 0
    assert V1.context_fingerprint(ctx) == V1.context_fingerprint(ctx.copy())


def test_identity_hashes_are_frozen():
    import json
    identity = json.loads((TREE / "target_identity.json").read_text())
    assert identity["target_sha256"] == GK.TARGET_SHA256
    assert identity["target_digest"] == GK.TARGET_DIGEST
    assert identity["graph_sha256"] == GK.GRAPH_SHA256
    assert identity["calibration_sha256"] == hashlib.sha256(
        ROOT.joinpath(*GK.CALIBRATION_REL).read_bytes()
    ).hexdigest()
    assert identity["source_tree"] == "stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq"


def test_trainer_wiring_and_forbidden_sources():
    trainer = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert 'ARM_NAME = "TIGER_2018_graphm4_v2_l3bias005_rq"' in trainer
    assert "strength=float(gate) * L1_BIAS_STRENGTH" in trainer
    assert "strength=float(gate) * L3_BIAS_STRENGTH" in trainer
    assert "L3_BIAS_STRENGTH        = 0.05" in trainer
    assert "V1.set_batch_ids(ids)" in trainer
    for name in ("v2_l3bias.py", "geokernel_v2_m4.py", "train_rqvae.py"):
        source = (TREE / name).read_text(encoding="utf-8").lower()
        for token in ("forman", "ollivier", "jaccard", "triangle_closure", "graphrecip", "issue729", "issue956"):
            assert token not in source, (name, token)
    assert "l3_target_loss" not in (TREE / "v2_l3bias.py").read_text(encoding="utf-8")


def test_export_load_smoke(m4_data):
    """A wrapped checkpoint must strip training buffers and reload without error."""
    import train_rqvae as T
    graph = V26._as_symmetric(m4_data["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(graph, m4_data["coords"].astype(np.float64), m4_data["valid"])
    V26.install(model, weights, m4_data["coords"].astype(np.float64), m4_data["valid"], strength=0.1, graph=graph)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    assert any(key.endswith("v26_marker") for key in state)
    other = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    result = other.load_state_dict(state)
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert type(other.rq.vq_layers[0]).__name__ == "L1GraphBiasVQ"
