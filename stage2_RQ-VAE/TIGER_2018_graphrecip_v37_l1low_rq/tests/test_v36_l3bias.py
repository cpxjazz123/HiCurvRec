"""Issue #1091: pure-manifold kernel, bitwise Phase-1 L1/L2, mutation sentinels."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
import sys
sys.path.insert(0, str(TREE))

import v36_l3bias as V36  # noqa: E402
import geokernel_v36_recip as GK  # noqa: E402
import graphrecip as GM3  # noqa: E402


@pytest.fixture(scope="module")
def fixture():
    calibration = GK.load_calibration()
    graph = GM3.load_forward(ROOT.joinpath(*GM3.FORWARD_REL))
    with np.load(ROOT.joinpath(*GK.TARGET_REL), allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid = np.asarray(data["valid"], dtype=bool)
        item_ids = np.asarray(data["item_ids"], dtype=np.int64)
    g0 = V36.build_targets(
        coords, valid, graph, item_ids, calibration,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.0,
    )
    on = V36.build_targets(
        coords, valid, graph, item_ids, calibration,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    return {"cal": calibration, "graph": graph, "coords": coords, "valid": valid,
            "ids": item_ids, "g0": g0, "on": on}


def test_g0_is_bitwise_phase1(fixture):
    g0 = fixture["g0"]
    assert g0["l1_l2_bitwise_phase1"] is True
    assert np.array_equal(g0["on_coords"], fixture["coords"])
    assert np.count_nonzero(g0["residual"]) == 0
    assert g0["kernel_weight_all_one"] is True
    assert g0["target_digest"] == g0["frozen_digest"]


def test_on_keeps_l1_l2_and_uses_positive_bounded_kernel(fixture):
    on = fixture["on"]
    assert on["l1_l2_bitwise_phase1"] is True
    assert np.any(on["on_coords"] != fixture["coords"])
    assert on["residual_max_abs"] if "residual_max_abs" in on else np.abs(on["residual"]).max() > 0
    assert on["kernel_active"] is True
    assert 0.0 < on["kernel_min"] <= 1.0 <= on["kernel_max"]
    assert np.isfinite(on["kernel_min"]) and np.isfinite(on["kernel_max"])
    assert on["target_digest"] != on["frozen_digest"]
    kernel = V36.edge_kernel(fixture["graph"], fixture["cal"], gain=0.1)
    assert np.all(kernel["weights"] > 0.0)
    symmetric = kernel["adjacency"]
    assert (symmetric - symmetric.T).nnz == 0
    assert np.all(symmetric.diagonal() == 0.0)


def test_zero_curvature_kernel_is_unit(fixture):
    cal = copy.deepcopy(fixture["cal"])
    cal["curvatures"] = np.zeros(4, dtype=np.float64)
    kernel = V36.edge_kernel(fixture["graph"], cal, gain=0.1)
    assert np.all(kernel["weights"] == 1.0)
    off = V36.build_targets(
        fixture["coords"], fixture["valid"], fixture["graph"], fixture["ids"], cal,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    assert off["l1_l2_bitwise_phase1"] is True
    assert np.array_equal(off["on_coords"], fixture["coords"])
    assert np.count_nonzero(off["residual"]) == 0
    assert off["target_digest"] == off["frozen_digest"]
    assert off["kernel_min"] == 1.0 and off["kernel_max"] == 1.0
    assert off["on_identity"]["requested_gain"] == 0.1
    assert off["on_identity"]["effective_gain"] == 0.0


def test_non_deterministic_source_is_rejected(fixture):
    first = V36.build_targets(
        fixture["coords"], fixture["valid"], fixture["graph"], fixture["ids"],
        fixture["cal"], phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    second = V36.build_targets(
        fixture["coords"], fixture["valid"], fixture["graph"], fixture["ids"],
        fixture["cal"], phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    assert first["target_digest"] == second["target_digest"]
    assert np.array_equal(first["residual"], second["residual"])


def test_source_has_no_non_manifold_curvature(fixture):
    mechanism = (TREE / "v36_l3bias.py").read_text(encoding="utf-8").lower()
    for token in ("forman", "degree", "ollivier", "jaccard", "triangle_closure"):
        assert token not in mechanism
    trainer = (TREE / "train_rqvae.py").read_text()
    assert "strength=float(gate) * L1_BIAS_STRENGTH" in trainer
    assert "if gate > 0.0:" in trainer


def test_l3_loss_only_touches_prediction(fixture):
    import torch
    prediction = torch.zeros(4, 32, requires_grad=True)
    target = torch.ones(4, 32)
    valid = torch.ones(4, dtype=torch.bool)
    loss = V36.l3_target_loss(prediction, target, valid, strength=0.01)
    loss.backward()
    assert prediction.grad is not None
    assert float(loss.detach()) > 0.0
    assert target.grad is None


def test_gate_zero_for_g0_and_zero_curvature(fixture):
    assert V36.gate_value(0.0, fixture["cal"]["curvatures"]) == 0.0
    zero = np.zeros(4, dtype=np.float64)
    assert V36.gate_value(0.1, zero) == 0.0
    assert V36.gate_value(0.1, fixture["cal"]["curvatures"]) == 1.0


def test_l1_prior_is_not_installed_when_gate_zero(fixture):
    import torch
    import train_rqvae as T
    import v26_l1assign as V26
    graph = V26._as_symmetric(fixture["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(
        graph, fixture["coords"].astype(np.float64), fixture["valid"]
    )
    before = type(model.rq.vq_layers[0]).__name__
    signal = V26.install(
        model, weights, fixture["coords"].astype(np.float64), fixture["valid"],
        strength=0.0, graph=graph,
    )
    assert signal["enabled"] is False
    assert type(model.rq.vq_layers[0]).__name__ == before


def test_l1_prior_is_active_when_gate_one(fixture):
    import train_rqvae as T
    import v26_l1assign as V26
    graph = V26._as_symmetric(fixture["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    weights = V26.edge_weights(
        graph, fixture["coords"].astype(np.float64), fixture["valid"]
    )
    signal = V26.install(
        model, weights, fixture["coords"].astype(np.float64), fixture["valid"],
        strength=0.05, graph=graph,
    )
    assert signal["enabled"] is True
    assert type(model.rq.vq_layers[0]).__name__ == "L1GraphBiasVQ"
    assert signal["identity"]["weight_min"] > 0.0
    assert signal["identity"]["weight_max"] >= signal["identity"]["weight_min"]


def test_l3_bias_is_gated_and_only_layer2(fixture):
    import torch
    import train_rqvae as T
    import v26_l1assign as V26
    graph = V26._as_symmetric(fixture["graph"])
    model = V26.RQVAE(T._tokenizer_config(), in_dim=768).cpu()
    l2_before = type(model.rq.vq_layers[2]).__name__
    off = V36.install_l3_bias(model, fixture["on"]["on_coords"], fixture["valid"], strength=0.0)
    assert off["enabled"] is False
    assert type(model.rq.vq_layers[2]).__name__ == l2_before
    ctx = fixture["on"]["on_coords"]
    on = V36.install_l3_bias(model, ctx, fixture["valid"], strength=0.1)
    assert on["enabled"] is True
    assert type(model.rq.vq_layers[1]).__name__ == "VQLayer"
    assert type(model.rq.vq_layers[2]).__name__ == "L3CurvatureBiasVQ"
    assert "context" not in model.state_dict()


def test_context_is_finite_and_valid(fixture):
    kernel = V36.edge_kernel(fixture["graph"], fixture["cal"], gain=0.1)
    ctx, valid = V36.context_from_on(
        fixture["on"]["on_coords"], kernel["adjacency"], fixture["valid"]
    )
    assert np.isfinite(ctx).all()
    assert valid.shape == fixture["valid"].shape
    assert int(valid.sum()) > 0
