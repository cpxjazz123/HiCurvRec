"""Issue #457: the uploader must reject Stage2 metrics that do not name the
candidate's declared graph target."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upload_stage3  # noqa: E402


def make_repo(tmp_path: Path, *, declared=True):
    repo = tmp_path / "repo"
    arm = "TIGER_test_rq"
    (repo / "stage2_RQ-VAE" / arm).mkdir(parents=True)
    constants = "TARGET_REL = ('results', 'research', 'target.npz')\n"
    if declared:
        constants += ("TARGET_SHA256 = %r\nTARGET_DIGEST = %r\nTARGET_RULE_ID = %r\n"
                      % ("a" * 64, "b" * 64, "test.target.v1"))
    (repo / "stage2_RQ-VAE" / arm / "graphcoord.py").write_text(constants)
    sid = repo / "results/stage2_RQ-VAE" / arm / "item_sids.json"
    sid.parent.mkdir(parents=True, exist_ok=True)
    sid.write_text('{"0": [0, 0, 0, 0]}')
    return repo, arm, sid


def write_metrics(repo: Path, arm: str, sid: Path, target: dict | None):
    digest = upload_stage3.sha256(sid)
    path = repo / "results/stage2_RQ-VAE" / arm / "stage2_metrics" / (digest + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sid_sha256": digest, "sid_path": str(sid)}
    if target is not None:
        payload["graph_target"] = target
    path.write_text(json.dumps(payload))
    return path


def target(sha="a" * 64, digest="b" * 64, rule="test.target.v1"):
    return {"path": "results/research/target.npz", "sha256": sha,
            "content_digest": digest, "rule_id": rule}


def test_matching_target_passes(tmp_path):
    repo, arm, sid = make_repo(tmp_path)
    write_metrics(repo, arm, sid, target())
    declared = upload_stage3.check_stage2_target(arm, sid, repo)
    assert declared["rule_id"] == "test.target.v1"


@pytest.mark.parametrize("bad", [
    None,
    target(rule="issue378"),
    target(sha="f" * 64),
    target(digest="f" * 64),
])
def test_missing_or_mismatching_target_is_rejected(tmp_path, bad):
    repo, arm, sid = make_repo(tmp_path)
    write_metrics(repo, arm, sid, bad)
    with pytest.raises(upload_stage3.TargetIdentityError):
        upload_stage3.check_stage2_target(arm, sid, repo)


def test_undeclared_candidate_source_is_rejected(tmp_path):
    repo, arm, sid = make_repo(tmp_path, declared=False)
    write_metrics(repo, arm, sid, target())
    with pytest.raises(upload_stage3.TargetIdentityError, match="undeclared"):
        upload_stage3.check_stage2_target(arm, sid, repo)


def test_missing_stage2_metrics_is_rejected(tmp_path):
    repo, arm, sid = make_repo(tmp_path)
    with pytest.raises(upload_stage3.TargetIdentityError, match="missing Stage2 metrics"):
        upload_stage3.check_stage2_target(arm, sid, repo)
