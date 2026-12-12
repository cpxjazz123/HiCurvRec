"""Issue #1091 mutation sentinels; every test kills one plausible regression."""
from __future__ import annotations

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
def base():
    cal = GK.load_calibration()
    graph = GM3.load_forward(ROOT.joinpath(*GM3.FORWARD_REL))
    with np.load(ROOT.joinpath(*GK.TARGET_REL), allow_pickle=False) as data:
        coords = np.asarray(data["coords"], dtype=np.float32)
        valid = np.asarray(data["valid"], dtype=bool)
        ids = np.asarray(data["item_ids"], dtype=np.int64)
    return cal, graph, coords, valid, ids


def test_mutation_g0_nonzero_residual_is_killed(base):
    cal, graph, coords, valid, ids = base
    result = V36.build_targets(
        coords, valid, graph, ids, cal,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.0,
    )
    assert np.count_nonzero(result["residual"]) == 0
    assert np.array_equal(result["on_coords"], coords)
    assert result["kernel_weight_all_one"]


def test_mutation_l1_l2_changed_is_killed(base):
    cal, graph, coords, valid, ids = base
    result = V36.build_targets(
        coords + np.float32(1.0), valid, graph, ids, cal,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    assert result["l1_l2_bitwise_phase1"] is False


def test_mutation_target_digest_changed_is_killed(base):
    cal, graph, coords, valid, ids = base
    true = V36.build_targets(
        coords, valid, graph, ids, cal,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    changed = V36.build_targets(
        coords + np.float32(1.0), valid, graph, ids, cal,
        phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1,
    )
    assert true["target_digest"] != changed["target_digest"]


def test_mutation_negative_kernel_is_rejected(base, monkeypatch):
    cal, graph, _, _, _ = base
    monkeypatch.setattr(GK, "kernel_value", lambda blocks, sigmas, curvatures, gain, lam=0.2: -np.ones(len(blocks)))
    with pytest.raises(ValueError, match="invalid K_geo adjacency"):
        V36.edge_kernel(graph, cal, gain=0.1)


def test_mutation_forbidden_source_is_killed():
    mechanism = (TREE / "v36_l3bias.py").read_text(encoding="utf-8").lower()
    for token in ("forman", "degree", "ollivier", "jaccard", "triangle_closure"):
        assert token not in mechanism
    trainer = (TREE / "train_rqvae.py").read_text()
    assert "strength=float(gate) * L1_BIAS_STRENGTH" in trainer
    assert "if gate > 0.0:" in trainer


def test_mutation_nondeterminism_is_killed(base):
    cal, graph, coords, valid, ids = base
    a = V36.build_targets(coords, valid, graph, ids, cal,
                          phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1)
    b = V36.build_targets(coords, valid, graph, ids, cal,
                          phase1_path=ROOT.joinpath(*GK.TARGET_REL), gain=0.1)
    assert a["target_digest"] == b["target_digest"]
    assert np.array_equal(a["residual"], b["residual"])
