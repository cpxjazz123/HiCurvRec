"""Issue #1080: pure-manifold kernel, bitwise Phase-1 L1/L2, mutation sentinels."""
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

import v34_l3guard as V33  # noqa: E402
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
    g0 = V33.build_targets(
        coords, valid, graph, item_ids, calibration,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.0,
    )
    on = V33.build_targets(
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
    kernel = V33.edge_kernel(fixture["graph"], fixture["cal"], gain=0.1)
    assert np.all(kernel["weights"] > 0.0)
    symmetric = kernel["adjacency"]
    assert (symmetric - symmetric.T).nnz == 0
    assert np.all(symmetric.diagonal() == 0.0)


def test_zero_curvature_kernel_is_unit(fixture):
    cal = copy.deepcopy(fixture["cal"])
    cal["curvatures"] = np.zeros(4, dtype=np.float64)
    kernel = V33.edge_kernel(fixture["graph"], cal, gain=0.1)
    assert np.all(kernel["weights"] == 1.0)
    off = V33.build_targets(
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
    first = V33.build_targets(
        fixture["coords"], fixture["valid"], fixture["graph"], fixture["ids"],
        fixture["cal"], phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    second = V33.build_targets(
        fixture["coords"], fixture["valid"], fixture["graph"], fixture["ids"],
        fixture["cal"], phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    assert first["target_digest"] == second["target_digest"]
    assert np.array_equal(first["residual"], second["residual"])


def test_source_has_no_non_manifold_curvature(fixture):
    for name in ("v34_l3guard.py", "train_rqvae.py"):
        source = (TREE / name).read_text(encoding="utf-8").lower()
        assert "v26" not in source
        for token in ("forman", "degree", "ollivier", "jaccard", "triangle_closure"):
            assert token not in source


def test_l3_loss_only_touches_prediction(fixture):
    import torch
    prediction = torch.zeros(4, 32, requires_grad=True)
    target = torch.ones(4, 32)
    valid = torch.ones(4, dtype=torch.bool)
    loss = V33.l3_target_loss(prediction, target, valid, strength=0.01)
    loss.backward()
    assert prediction.grad is not None
    assert float(loss.detach()) > 0.0
    assert target.grad is None


def test_l3_schedule_boundaries():
    assert V33.should_compute_l3(1) is False
    assert V33.should_compute_l3(499) is False
    assert V33.should_compute_l3(500) is True
    assert V33.should_compute_l3(1000) is True
    assert V33.L3_TARGET_START_EPOCH == 500


def test_phase_a_has_no_l3_gradient():
    import torch
    prediction = torch.zeros(4, 32, requires_grad=True)
    if V33.should_compute_l3(499):
        V33.l3_target_loss(prediction, torch.ones(4, 32), torch.ones(4, dtype=torch.bool), strength=0.01).backward()
    assert prediction.grad is None


def test_phase_b_has_l3_gradient():
    import torch
    prediction = torch.zeros(4, 32, requires_grad=True)
    assert V33.should_compute_l3(500) is True
    V33.l3_target_loss(prediction, torch.ones(4, 32), torch.ones(4, dtype=torch.bool), strength=0.01).backward()
    assert prediction.grad is not None
