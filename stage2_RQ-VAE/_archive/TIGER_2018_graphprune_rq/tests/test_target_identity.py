"""Issue #449: the candidate must bind training, head and metrics to one target."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
ARM = "TIGER_2018_graphprune_rq"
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
    other_path = REPO / "results/research/curvature_gain/graph_coords_possupp.npz"
    other = GraphTarget(path=other_path, identity={
        "schema": "genrec.curvature_gain.target_identity/1",
        "path": str(other_path),
        "sha256": "d9e036549476da59db4d1a300f7d56c4c97f5b8cbe458da65f6abe2407e75f93",
        "content_digest": "230f6048b6e68d61c64ed72ab247f397ef2a5d5debe2816f5a54b82f617004b7",
        "rule_id": "curvature_gain.positive_suppression.v1",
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
