"""Issue #1054 gate tests: five identical copies, decisions, default OFF."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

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
TARGETS = {
    "wedge": ROOT / "results/research/issue501/motif_wedge_coords.npz",
    "m4": ROOT / "results/research/issue495/motif_sq_coords.npz",
    "m3": ROOT / "results/research/issue488/motif_tri_coords.npz",
    "recip": ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
    "ffl": ROOT / "results/research/issue498/motif_ffl_coords.npz",
}
CALIBRATIONS = {
    "wedge": ROOT / "results/research/issue572/motif_wedge_curvdiff_coords.npz",
    "m4": ROOT / "results/research/issue553/motif_m4_curvdiff_coords.npz",
    "m3": ROOT / "results/research/issue572/motif_tri_curvdiff2_coords.npz",
    "recip": ROOT / "results/research/issue729/motif_recip_mixed_coords.npz",
    "ffl": ROOT / "results/research/issue600/motif_ffl_curvdiff_coords.npz",
}
GAINS = {
    "wedge": 0.40509366091111926,
    "m4": 0.11637523745540235,
    "m3": 0.16092168717454267,
    "recip": 0.46827845433839166,
    "ffl": 0.19803038547465807,
}
EXPECTED = {
    "wedge": (False, "condition_number_above_max"),
    "m4": (False, "condition_number_above_max"),
    "m3": (True, "well_conditioned"),
    "recip": (False, "coverage_below_min"),
    "ffl": (True, "well_conditioned"),
}

sys.path.insert(0, str(TREES["m3"]))
import gate  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_five_gate_copies_are_identical():
    hashes = {motif: _sha256(tree / "gate.py") for motif, tree in TREES.items()}
    assert len(set(hashes.values())) == 1, hashes


def test_thresholds_are_pre_registered():
    assert gate.CONDITION_NUMBER_MAX == 1.30
    assert gate.COVERAGE_MIN == 0.50
    assert gate.EFFECTIVE_RANK_MIN == 30.0
    assert gate.CURVATURE_NORM_MIN == 1e-12
    assert gate.GAIN_MIN == 1e-12


def test_default_decision_is_off():
    for motif in TREES:
        with np.load(TARGETS[motif], allow_pickle=False) as target:
            target_arrays = {key: np.asarray(target[key]) for key in target.files}
        with np.load(CALIBRATIONS[motif], allow_pickle=False) as calibration:
            calibration_arrays = {"curvatures": np.asarray(calibration["curvatures"])}
        sig = gate.signals(target_arrays, calibration_arrays, gain=GAINS[motif])
        decision = gate.should_activate(sig)
        assert decision["activate"] is False, motif
        assert decision["reason"] == "mechanism_not_wired", motif


def test_five_motif_decisions_match_preregistration():
    for motif in TREES:
        with np.load(TARGETS[motif], allow_pickle=False) as target:
            target_arrays = {key: np.asarray(target[key]) for key in target.files}
        with np.load(CALIBRATIONS[motif], allow_pickle=False) as calibration:
            calibration_arrays = {"curvatures": np.asarray(calibration["curvatures"])}
        sig = gate.signals(target_arrays, calibration_arrays, gain=GAINS[motif])
        decision = gate.should_activate(
            sig, mechanism_wired=True, graph_regime_probe_passed=True
        )
        active, reason = EXPECTED[motif]
        assert decision["activate"] is active, (motif, decision)
        assert decision["reason"] == reason, (motif, decision)


def test_gate_source_has_no_motif_names():
    source = (TREES["m3"] / "gate.py").read_text().lower()
    for name in ("wedge", "m4", "m3", "recip", "ffl"):
        assert name not in source, name


def test_off_target_bitwise_for_five():
    for motif in TREES:
        with np.load(TARGETS[motif], allow_pickle=False) as data:
            reference = {key: np.asarray(data[key]) for key in data.files}
        off = gate.off_target(TARGETS[motif])
        assert set(off) == set(reference), motif
        for key in reference:
            assert np.array_equal(off[key], reference[key]), (motif, key)
        assert np.asarray(off["content_digest"]).item() == np.asarray(
            reference["content_digest"]
        ).item(), motif
