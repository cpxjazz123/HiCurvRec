"""The optional target-identity sidecar (issue #545)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.stage4.target_identity import TargetIdentityError, declared_target  # noqa: E402

ARM = "TIGER_sidecar_rq"


def test_sidecar_declares_a_target_built_by_a_new_module(tmp_path: Path):
    sidecar = tmp_path / "stage2_RQ-VAE" / ARM / "target_identity.json"
    sidecar.parent.mkdir(parents=True)
    payload = {
        "schema": "genrec.issue545.motif_tri_curvdiff/1",
        "path": "results/research/issue545/coords.npz",
        "sha256": "d" * 64,
        "content_digest": "e" * 64,
        "rule_id": "genrec.issue545.motif_tri_curvdiff/1",
    }
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    got = declared_target(ARM, tmp_path)
    assert got == {key: payload[key] for key in ("schema", "path", "sha256", "content_digest", "rule_id")}


def test_sidecar_wins_over_the_legacy_graphcoord_declaration(tmp_path: Path):
    arm = tmp_path / "stage2_RQ-VAE" / ARM
    arm.mkdir(parents=True)
    (arm / "graphcoord.py").write_text(
        "TARGET_REL = ('results', 'legacy.npz')\n"
        "TARGET_SHA256 = %r\nTARGET_DIGEST = %r\nTARGET_RULE_ID = %r\n" % ("a" * 64, "b" * 64, "legacy"),
        encoding="utf-8")
    sidecar = arm / "target_identity.json"
    sidecar.write_text(json.dumps({"path": "results/new.npz", "sha256": "c" * 64,
                                   "content_digest": "d" * 64, "rule_id": "new"}), encoding="utf-8")
    got = declared_target(ARM, tmp_path)
    assert got["path"] == "results/new.npz" and got["rule_id"] == "new"


def test_malformed_sidecar_fails_closed(tmp_path: Path):
    sidecar = tmp_path / "stage2_RQ-VAE" / ARM / "target_identity.json"
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({"path": "x"}), encoding="utf-8")
    with pytest.raises(TargetIdentityError):
        declared_target(ARM, tmp_path)
