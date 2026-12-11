"""Issue #1054: five trainers use the gated target; OFF/ON evidence matches."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ISSUE = HERE.parents[1]
ROOT = HERE.parents[4]
TREES = {
    "wedge": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
    "m4": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
    "m3": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
    "recip": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
    "ffl": ROOT / "stage2_RQ-VAE/_archive/TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
}
EXPECTED = {
    "wedge": (False, "condition_number_above_max"),
    "m4": (False, "condition_number_above_max"),
    "m3": (True, "well_conditioned"),
    "recip": (False, "coverage_below_min"),
    "ffl": (True, "well_conditioned"),
}
sys.path.insert(0, str(TREES["m3"]))
import gated_target  # noqa: E402


def test_trainers_use_gated_target_and_kernel_build():
    for motif, tree in TREES.items():
        text = (tree / "train_rqvae.py").read_text()
        assert "import gated_target as GT" in text, motif
        assert "GT.build_gated_target(" in text, motif
        assert "build_target=GK.build_target" in text, motif
        assert "calibration = GK.load_calibration()" in text, motif
        assert "import geokernel_" in text, motif
        assert "GT.load_probe_passed(" in text, motif


def test_wiring_probe_evidence_matches_preregistration():
    path = ISSUE / "wiring_probe.json"
    assert path.is_file(), "run wiring_probe.py with the Stage2 interpreter first"
    report = json.loads(path.read_text())
    assert report["schema"] == "genrec.issue1054.wiring_probe/1"
    for motif, (active, reason) in EXPECTED.items():
        entry = report["motifs"][motif]
        assert entry["decision_default"]["activate"] is False, motif
        assert entry["decision_default"]["reason"] == "mechanism_not_wired", motif
        assert entry["decision_with_fixture"]["activate"] is active, motif
        assert entry["decision_with_fixture"]["reason"] == reason, motif
        assert entry["gated_branch"] == ("ON" if active else "OFF"), motif
        assert entry["off_bitwise"] is True, motif
        assert entry["off_target_digest"] == entry["frozen_digest"], motif
        direct = entry["direct_kernel_build"]
        assert direct["gain"] > 0, motif
        assert direct["kernel_active"] is True, motif
        assert direct["kernel_weight_all_one"] is False, motif
        assert direct["differs_from_frozen"] is True, motif
        if active:
            assert entry["gated_target_digest"] != entry["frozen_digest"], motif
            assert entry["gated_target_sha256"], motif
        else:
            assert entry["gated_target_digest"] is None, motif


def test_probe_fixtures_are_formal_and_accepted():
    receipt_dir = ISSUE / "probe_receipts"
    arms = {
        "wedge": "TIGER_2018_graphwedge_geokernel_phase3_sametarget_rq",
        "m4": "TIGER_2018_graphm4_geokernel_phase3_sametarget_rq",
        "m3": "TIGER_2018_graphm3_geokernel_phase3_sametarget_rq",
        "recip": "TIGER_2018_graphrecip_geokernel_phase3_sametarget_rq",
        "ffl": "TIGER_2018_graphffl_geokernel_phase3_sametarget_rq",
    }
    for motif, arm in arms.items():
        path = receipt_dir / f"{motif}.json"
        assert path.is_file(), motif
        assert gated_target.load_probe_passed(path, arm) is True, motif
        assert gated_target.load_probe_passed(path, arm + "-wrong") is False, motif
