"""Unit tests for the ten-mechanism audit statuses (no real training data needed)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_ten  # noqa: E402

TRAINER = audit_ten.TRAINER_SHA
BAR = audit_ten.BAR


def write_sid(root: Path, arm: str, run: str, codes):
    d = root / "results/stage2_RQ-VAE/_runs" / run / arm / "result"
    d.mkdir(parents=True)
    sid = {str(i): c for i, c in enumerate(codes)}
    (d / "item_sids.json").write_text(json.dumps(sid))
    return d / "item_sids.json"


def write_stage3(root: Path, arm: str, gen: str, sid_sha: str, r10: float,
                 epochs: int = 150, trainer: str = TRAINER, world: int = 1):
    d = root / "results/stage3_T5Train" / arm / "logs/Amazon_2018_Instruments" / gen
    d.mkdir(parents=True)
    (d / "test_final.json").write_text(json.dumps({
        "sid_sha256": sid_sha,
        "test_recall@10": r10,
        "stage3_completed_epochs": epochs,
        "stage3_trainer_sha256": trainer,
        "stage3_world_size": world,
    }))


def write_evidence(root: Path, arm: str, sid_sha: str, align=True, reload_ok=True):
    d = root / "results/research/issue354/mechanism_evidence" / arm
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid_sha}.json").write_text(json.dumps({
        "alignment": {"checked": align},
        "real_path": {"checkpoint_reload_ok": reload_ok},
    }))


def sha(path: Path) -> str:
    return audit_ten.sha256_file(str(path))


def make_repo(tmp_path: Path):
    arm = audit_ten.ARMS[0][1]
    # unique triples: collision 0
    good = [[i, i, i] for i in range(50)]
    sid_good = write_sid(tmp_path, arm, "run_good", good)
    # all identical triples: collision 1.0
    bad = [[0, 0, 0] for _ in range(50)]
    write_sid(tmp_path, arm, "run_bad", bad)
    return arm, sid_good


def test_metric_pass_needs_no_mechanism_evidence(tmp_path):
    arm, sid_good = make_repo(tmp_path)
    write_stage3(tmp_path, arm, "gen1", sha(sid_good), BAR + 0.01)
    rows = audit_ten.audit(str(tmp_path))
    row = next(r for r in rows[0]["versions"] if r["collision"] == 0.0)
    assert row["status"] == "METRIC_PASS"


def test_repro_pass_requires_both_mechanism_flags(tmp_path):
    arm, sid_good = make_repo(tmp_path)
    write_stage3(tmp_path, arm, "gen1", sha(sid_good), BAR + 0.01)
    write_evidence(tmp_path, arm, sha(sid_good), align=True, reload_ok=False)
    rows = audit_ten.audit(str(tmp_path))
    row = next(r for r in rows[0]["versions"] if r["collision"] == 0.0)
    assert row["status"] == "METRIC_PASS"
    write_evidence(tmp_path, arm, sha(sid_good), align=True, reload_ok=True)
    rows = audit_ten.audit(str(tmp_path))
    row = next(r for r in rows[0]["versions"] if r["collision"] == 0.0)
    assert row["status"] == "REPRO_PASS"


def test_protocol_mismatch_blocks_pass(tmp_path):
    arm, sid_good = make_repo(tmp_path)
    write_stage3(tmp_path, arm, "gen1", sha(sid_good), BAR + 0.01, trainer="deadbeef")
    rows = audit_ten.audit(str(tmp_path))
    row = next(r for r in rows[0]["versions"] if r["collision"] == 0.0)
    assert row["status"] == "PROTOCOL_FAIL"


def test_gate_reject_dominates(tmp_path):
    arm, sid_good = make_repo(tmp_path)
    write_stage3(tmp_path, arm, "gen1", sha(sid_good), BAR + 0.01)
    rows = audit_ten.audit(str(tmp_path))
    row = next(r for r in rows[0]["versions"] if r["collision"] > 0.9)
    assert row["status"] == "GATE_REJECT"


def test_historical_repro_pass_kept_when_newer_version_fails(tmp_path):
    arm, sid_good = make_repo(tmp_path)
    write_stage3(tmp_path, arm, "gen1", sha(sid_good), BAR + 0.01)
    write_evidence(tmp_path, arm, sha(sid_good), align=True, reload_ok=True)
    # newer, gate-rejected version must not erase the older REPRO_PASS
    sid_new = tmp_path / "results/stage2_RQ-VAE/_runs/run_bad" / arm / "result/item_sids.json"
    os.utime(sid_new, (sid_new.stat().st_atime + 10, sid_new.stat().st_mtime + 10))
    rows = audit_ten.audit(str(tmp_path))
    assert rows[0]["group_status"] == "REPRO_PASS"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
