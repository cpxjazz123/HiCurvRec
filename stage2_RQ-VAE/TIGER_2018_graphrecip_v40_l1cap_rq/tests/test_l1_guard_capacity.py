"""Issue #929: capacity-aware L1 guard regression tests."""
import json
import sys
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import l1_guard_capacity as G  # noqa: E402


def test_healthy_v28_wedge_is_ok():
    verdict = G.classify({"l1_collision": 0.9752066115702479, "l1_unique": 246})
    assert verdict["k"] == 256 and verdict["n"] == 9922
    assert verdict["capacity_floor"] == pytest.approx(1 - 256 / 9922, abs=1e-15)
    assert verdict["l1_norm"] == pytest.approx(
        (0.9752066115702479 - (1 - 256 / 9922)) / (256 / 9922), rel=0, abs=1e-12)
    assert verdict["l1_norm"] < 0.5
    assert verdict["l1_collapse"] is False
    assert verdict["counts_for_mechanism"] is True
    assert verdict["verdict"] == "OK"


def test_healthy_v35_is_ok():
    verdict = G.classify({"l1_collision": 0.9750050393065914, "l1_unique": 248})
    assert verdict["l1_collapse"] is False
    assert verdict["counts_for_mechanism"] is True


def test_near_capacity_floor_but_healthy_is_ok():
    payload = {"l1_collision": 1 - 256 / 9922 + 0.001, "l1_unique": 250}
    verdict = G.classify(payload)
    assert verdict["l1_norm"] < 0.5 and verdict["l1_collapse"] is False


def test_single_code_collapse_is_flagged():
    payload = {"l1_collision": 1 - 1 / 9922, "l1_unique": 1}
    verdict = G.classify(payload)
    assert verdict["l1_unique"] == 1
    assert verdict["l1_norm"] > 0.5
    assert verdict["l1_collapse"] is True
    assert verdict["counts_for_mechanism"] is False
    assert verdict["verdict"] == "COLLAPSE"


def test_partial_collapse_above_half_norm_is_flagged():
    payload = {"l1_collision": 1 - 256 / 9922 + 0.02, "l1_unique": 250}
    assert G.classify(payload)["l1_collapse"] is True


def test_explicit_k_and_n_are_honoured():
    verdict = G.classify({"l1_collision": 0.9, "l1_unique": 4},
                         k=8, n=100)
    assert verdict["k"] == 8 and verdict["n"] == 100
    assert verdict["capacity_floor"] == pytest.approx(0.92)
    assert verdict["l1_norm"] == pytest.approx(-0.25)


def test_missing_fields_fail_closed():
    with pytest.raises(ValueError):
        G.classify({"l1_collision": 0.9})
    with pytest.raises(ValueError):
        G.classify({"l1_collision": 0.9, "l1_unique": 300})
    with pytest.raises(ValueError):
        G.classify({"l1_collision": 1.5, "l1_unique": 10})


def test_file_interface_reads_metrics_json(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"l1_collision": 0.9752066115702479, "l1_unique": 246}))
    assert G.classify_file(path)["verdict"] == "OK"


def test_v40_l1_capacity_512_is_honoured_from_payload():
    verdict = G.classify({"l1_collision": 0.95, "l1_unique": 500,
                          "l1_codebook_size": 512, "items": 9922})
    assert verdict["k"] == 512
    assert verdict["l1_collision"] == 0.95
    assert verdict["l1_unique"] == 500
    assert verdict["l1_norm"] == pytest.approx(
        (0.95 - (1 - 512 / 9922)) / (512 / 9922), rel=0, abs=1e-12)
    assert verdict["verdict"] == "OK"
