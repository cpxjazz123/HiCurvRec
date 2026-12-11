"""Issue #923: L1 collapse guard (report/admission layer, no training logic)."""
import json
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import l1_guard as G  # noqa: E402


def test_collapse_threshold_is_strictly_above_half():
    assert G.L1_COLLAPSE_THRESHOLD == 0.5
    assert G.l1_collapse(0.0) is False
    assert G.l1_collapse(0.5) is False
    assert G.l1_collapse(0.5000001) is True
    assert G.l1_collapse(0.9746) is True


def test_classify_marks_collapsed_runs_as_not_counting():
    collapsed = G.classify({"l1_collision": 0.9746, "l2_collision": 0.3447, "l3_collision": 0.0379})
    assert collapsed["l1_collapse"] is True
    assert collapsed["counts_for_mechanism"] is False
    assert collapsed["collisions"]["l1"] == 0.9746
    healthy = G.classify({"l1_collision": 0.2, "l2_collision": 0.1, "l3_collision": 0.03})
    assert healthy["l1_collapse"] is False
    assert healthy["counts_for_mechanism"] is True


def test_reads_stage2_metrics_payload(tmp_path):
    payload = {"l1_collision": 0.9746018947792784,
               "l2_collision": 0.3446885708526507,
               "l3_collision": 0.03789558556742589}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(payload))
    verdict = G.classify_file(path)
    assert verdict["l1_collapse"] is True
    assert verdict["counts_for_mechanism"] is False


def test_missing_collision_fails_closed(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"l3_collision": 0.03}))
    with pytest.raises(ValueError):
        G.classify_file(path)
