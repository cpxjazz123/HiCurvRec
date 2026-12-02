"""Issue #449: the candidate must bind training, head and metrics to one target."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphpos_rq"
sys.path.insert(0, str(REPO / "stage2_RQ-VAE" / ARM))
from graphcoord import GraphTarget, TARGET_RULE_ID, validate_metrics_binding  # noqa: E402

OLD = REPO / "results/research/issue378/graph_coords.npz"


def test_declared_target_is_loaded():
    target = GraphTarget()
    assert target.rule_id == TARGET_RULE_ID
    assert target.identity()["sha256"] == target.target_sha256
    assert target.identity()["content_digest"] == target.digest


def test_a_different_identity_loads_different_arrays():
    target = GraphTarget()
    other_path = REPO / "results/research/curvature_gain/graph_coords_prune.npz"
    other = GraphTarget(path=other_path, identity={
        "schema": "genrec.curvature_gain.target_identity/1",
        "path": str(other_path),
        "sha256": "37f1241c9ef9717fbd2212adb46e6960bee7563b87bd5399e1cef746fd806a59",
        "content_digest": "f033e08dd1454d4500b661c2036c6e5bfaf125e23d9a353487249ee1086c4c5b",
        "rule_id": "curvature_gain.quartile_prune.v1",
    })
    assert other.rule_id != target.rule_id
    assert other.coords.shape == target.coords.shape
    assert not (other.coords == target.coords).all()


def test_old_target_fallback_is_rejected():
    with pytest.raises(ValueError):
        GraphTarget(path=OLD)


def test_wrong_rule_id_is_rejected():
    identity = GraphTarget().identity()
    identity["rule_id"] = "not-the-declared-rule"
    with pytest.raises(ValueError):
        GraphTarget(identity=identity)


def test_metrics_with_old_target_metadata_do_not_bind():
    target = GraphTarget()
    old_metrics = {"graph_target": {
        "path": str(OLD),
        "sha256": "a386926afbe315bf0e41703652218f11011409134f87e124dd69b4e5db9971ef",
        "content_digest": "3b77e7b0f69713ef3e20e1c765e85bd29029f043b8b3ed70aa447e03afae219c",
        "rule_id": "issue378",
    }}
    with pytest.raises(ValueError):
        validate_metrics_binding(old_metrics, target)
