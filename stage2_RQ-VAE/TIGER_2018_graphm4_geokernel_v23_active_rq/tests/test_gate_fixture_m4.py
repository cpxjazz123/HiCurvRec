"""Issue #1057: a wiring fixture must never satisfy the graph-regime gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import gated_target as GT  # noqa: E402


def _receipt(path: Path, *, fixture: bool) -> Path:
    payload = {
        "passed": True,
        "formal": True,
        "arm": "ARM",
        "epochs": 520,
        "ramp_start_epoch": 500,
        "graph_loss_seen": True,
    }
    if fixture:
        payload.update({"fixture": True, "note": "wiring fixture, not a run"})
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_fixture_receipt_is_rejected(tmp_path):
    assert GT.load_probe_passed(_receipt(tmp_path / "fixture.json", fixture=True), "ARM") is False


def test_formal_receipt_is_accepted(tmp_path):
    assert GT.load_probe_passed(_receipt(tmp_path / "formal.json", fixture=False), "ARM") is True
