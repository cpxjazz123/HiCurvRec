"""Issue #416: the ten-group gate never closes on a subset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ten_group_gate as gate  # noqa: E402


def _make_repo(tmp: Path, rows):
    """Build the minimal evidence tree for one scenario.

    ``rows`` maps arm -> dict(r10=..., with_trace=..., with_metric=..., mechanism=...)
    """
    ledger = {}
    for i, row in enumerate(gate.GROUPS, start=1):
        arm = row["arm"]
        spec = rows.get(row["id"])
        run = tmp / "results" / "stage2_RQ-VAE" / "_runs" / f"run{i}" / arm / "result"
        run.mkdir(parents=True)
        (run / "item_sids.json").write_text("{}")
        gen = tmp / "results" / "stage3_T5Train" / arm / "logs" / "g1"
        gen.mkdir(parents=True)
        if spec is None:
            # No Stage3 evidence at all: the row must stay pending.
            payload = {}
            (gen / "test_final.json").write_text(json.dumps(payload))
        else:
            payload = {}
            if spec.get("with_metric", True):
                payload["test_recall@10"] = spec.get("r10", 0.09)
            (gen / "test_final.json").write_text(json.dumps(payload))
            if spec.get("with_trace", True):
                (gen / "decode_trace.npz").write_bytes(b"fake")
        ledger[str(i)] = {"arm": arm, "files": {}}
    path = tmp / "results" / "research" / "issue139" / "r2_ledger.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(ledger))
    return tmp


def test_one_success_nine_incomplete_is_not_closeable(tmp_path):
    repo = _make_repo(tmp_path, {"1-letter": {"r10": 0.1023}})
    verdict = gate.evaluate(repo)
    assert verdict["success"] == 1
    assert verdict["closeable"] is False and verdict["verdict"] == "in_progress"


def test_nine_success_one_fail_is_not_closeable(tmp_path):
    rows = {g["id"]: {"r10": 0.10} for g in gate.GROUPS}
    rows["2-cost"] = {"r10": 0.05}  # evidence present, below the threshold
    repo = _make_repo(tmp_path, rows)
    saved = gate.MECHANISM_MISMATCH
    gate.MECHANISM_MISMATCH = set()
    try:
        verdict = gate.evaluate(repo)
    finally:
        gate.MECHANISM_MISMATCH = saved
    assert verdict["success"] == 9 and verdict["closeable"] is False


def test_missing_raw_metric_is_not_closeable(tmp_path):
    rows = {g["id"]: {"r10": 0.10} for g in gate.GROUPS}
    rows["1-letter"] = {"r10": 0.10, "with_metric": False}
    repo = _make_repo(tmp_path, rows)
    verdict = gate.evaluate(repo)
    assert verdict["closeable"] is False
    row = next(r for r in verdict["groups"] if r["id"] == "1-letter")
    assert row["status"] == "pending" and "raw-recall@10" in row["reason"]


def test_all_ten_verified_evidence_closes(tmp_path):
    rows = {g["id"]: {"r10": 0.10} for g in gate.GROUPS}
    repo = _make_repo(tmp_path, rows)
    # The three adaptation/superseded mechanisms never count as success.
    verdict = gate.evaluate(repo)
    assert verdict["success"] == 7 and verdict["closeable"] is False
    # With main-path mechanisms only, ten successes still need the reload receipts.
    saved = gate.MECHANISM_MISMATCH
    gate.MECHANISM_MISMATCH = set()
    try:
        verdict = gate.evaluate(repo)
        assert verdict["success"] == 10 and verdict["closeable"] is False
        verified = repo / "results" / "research" / "issue354" / "verified"
        verified.mkdir(parents=True)
        for row in gate.GROUPS:
            (verified / f"{row['arm']}.json").write_text("{}")
        verdict = gate.evaluate(repo)
    finally:
        gate.MECHANISM_MISMATCH = saved
    assert verdict["success"] == 10 and verdict["closeable"] is True
    assert verdict["verdict"] == "completed"
