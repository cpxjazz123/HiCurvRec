"""Issue #1053 gate prototype tests: OFF bitwise, ON decision, no motif names."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve()
ISSUE = HERE.parents[1]
ROOT = HERE.parents[4]
sys.path.insert(0, str(ISSUE))

import gate  # noqa: E402
import gate_reference  # noqa: E402

MOTIFS = {
    "wedge": {
        "target": ROOT / "results/research/issue501/motif_wedge_coords.npz",
        "calibration": ROOT / "results/research/issue572/motif_wedge_curvdiff_coords.npz",
        "stats": ROOT / "results/research/issue572/curvdiff_stats.json",
        "sha256": "2b11bac6204666ea1356b1cff62a7b728e239d2757cf521fd3c20bcda6d50c32",
        "off_reason": "condition_number_above_max",
        "on": False,
    },
    "m4": {
        "target": ROOT / "results/research/issue495/motif_sq_coords.npz",
        "calibration": ROOT / "results/research/issue553/motif_m4_curvdiff_coords.npz",
        "stats": ROOT / "results/research/issue553/curvdiff_stats.json",
        "sha256": "adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007",
        "off_reason": "condition_number_above_max",
        "on": False,
    },
    "m3": {
        "target": ROOT / "results/research/issue488/motif_tri_coords.npz",
        "calibration": ROOT / "results/research/issue572/motif_tri_curvdiff2_coords.npz",
        "stats": ROOT / "results/research/issue572/curvdiff_m3_stats.json",
        "sha256": "25cc820cd78e42cf8bedb408d5f6ffae6a440909a0653927a18f1c93e19c5ca1",
        "off_reason": None,
        "on": True,
    },
    "recip": {
        "target": ROOT / "results/research/issue956/graphrecip_k64_base_coords.npz",
        "calibration": ROOT / "results/research/issue729/motif_recip_mixed_coords.npz",
        "stats": ROOT / "results/research/issue729/mixed_curvdiff_stats.json",
        "sha256": "e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23",
        "off_reason": "coverage_below_min",
        "on": False,
    },
    "ffl": {
        "target": ROOT / "results/research/issue498/motif_ffl_coords.npz",
        "calibration": ROOT / "results/research/issue600/motif_ffl_curvdiff_coords.npz",
        "stats": ROOT / "results/research/issue600/curvdiff_stats_ffl.json",
        "sha256": "35653c7341109bd0fd29c92e6aa0483aa3bc2d81631f216a6ea415b93bfa8126",
        "off_reason": None,
        "on": True,
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_off_target_bitwise_all_five():
    for motif, spec in MOTIFS.items():
        with np.load(spec["target"], allow_pickle=False) as data:
            reference = {key: np.array(data[key], copy=True) for key in data.files}
        off = gate.off_target(spec["target"], expected_sha256=spec["sha256"])
        assert set(off) == set(reference), motif
        for key in reference:
            assert np.array_equal(off[key], reference[key]), (motif, key)
        assert np.asarray(off["content_digest"]).item() == np.asarray(
            reference["content_digest"]
        ).item(), motif
        assert _sha256(spec["target"]) == spec["sha256"], motif


def test_off_target_sha_mismatch_raises():
    spec = MOTIFS["m3"]
    with pytest.raises(ValueError):
        gate.off_target(spec["target"], expected_sha256="0" * 64)


def test_off_identity_records_archived_digest():
    spec = MOTIFS["m3"]
    payload = gate.identity(spec["target"])
    assert payload["branch"] == "OFF"
    assert payload["kernel_active"] is False
    assert payload["kernel_weight_all_one"] is True
    assert payload["target_sha256"] == spec["sha256"]
    with np.load(spec["target"], allow_pickle=False) as data:
        assert payload["content_digest"] == str(data["content_digest"].item())


def test_signals_known_answer():
    target = {"coords": np.array([[3.0, 0.0], [0.0, 1.0]]), "valid": np.array([True, True])}
    calibration = {"curvatures": np.array([1.0, 0.0, 0.0, 0.0])}
    sig = gate.signals(target, calibration, gain=1.0)
    assert sig["n_valid"] == 2
    assert sig["coverage"] == pytest.approx(1.0)
    assert sig["condition_number"] == pytest.approx(3.0)
    assert sig["effective_rank"] == pytest.approx((9.0 + 1.0) ** 2 / (81.0 + 1.0))
    assert sig["top_k_energy"]["1"] == pytest.approx(0.9)
    assert sig["negative_mass"] == pytest.approx(0.0)
    assert sig["alpha_asymmetry"] == pytest.approx(0.0)
    assert sig["w_score_transition"] == pytest.approx(1.0)
    assert sig["signed_local_gate"] == pytest.approx(0.0)
    assert sig["effective_abs_weight"] == pytest.approx(0.0)
    assert sig["effective_norm_weight"] == pytest.approx(0.5)
    assert sig["effective_local_weight"] == pytest.approx(1.0)


def test_signals_match_independent_reference():
    for motif, spec in MOTIFS.items():
        sig = gate.signals(
            spec["target"], spec["calibration"], gain=gate.gain_from_stats(spec["stats"])
        )
        ref = gate_reference.reference_signals(
            gate.off_target(spec["target"]),
            gate.off_target(spec["calibration"]),
            gain=gate.gain_from_stats(spec["stats"]),
        )
        assert sig["n_valid"] == ref["n_valid"], motif
        for key in (
            "coverage", "condition_number", "effective_rank", "curvature_norm",
            "negative_mass", "alpha_asymmetry", "anisotropy", "w_score_transition",
            "signed_local_gate", "effective_abs_weight", "effective_norm_weight",
            "effective_local_weight",
        ):
            assert sig[key] == pytest.approx(ref[key], rel=1e-9, abs=1e-12), (motif, key)
        for k in ("1", "2", "4", "8", "16", "30", "32"):
            assert sig["top_k_energy"][k] == pytest.approx(
                ref["top_k_energy"][k], rel=1e-9, abs=1e-12
            ), (motif, k)


def test_should_activate_truth_table():
    good = {
        "finite": True,
        "curvature_norm": 1.0,
        "gain": 0.1,
        "coverage": 0.9,
        "condition_number": 1.1,
        "effective_rank": 32.0,
    }
    assert gate.should_activate(good)["reason"] == "mechanism_not_wired"
    assert gate.should_activate(good, mechanism_wired=True)["reason"] == (
        "graph_regime_probe_not_passed"
    )
    assert gate.should_activate(
        good, mechanism_wired=True, graph_regime_probe_passed=True
    )["activate"] is True
    for key, value, reason in (
        ("finite", False, "signal_not_finite"),
        ("curvature_norm", 0.0, "zero_curvature"),
        ("gain", 0.0, "zero_gain"),
        ("coverage", 0.49, "coverage_below_min"),
        ("condition_number", 1.31, "condition_number_above_max"),
        ("effective_rank", 29.9, "effective_rank_below_min"),
    ):
        broken = dict(good)
        broken[key] = value
        decision = gate.should_activate(
            broken, mechanism_wired=True, graph_regime_probe_passed=True
        )
        assert decision["activate"] is False, (key, decision)
        assert decision["reason"] == reason, (key, decision)


def test_real_five_off_on_table():
    for motif, spec in MOTIFS.items():
        sig = gate.signals(
            spec["target"], spec["calibration"], gain=gate.gain_from_stats(spec["stats"])
        )
        off = gate.should_activate(sig)
        assert off["activate"] is False, motif
        assert off["reason"] == "mechanism_not_wired", motif

        no_graph_probe = gate.should_activate(sig, mechanism_wired=True)
        assert no_graph_probe["reason"] == "graph_regime_probe_not_passed", motif

        decision = gate.should_activate(
            sig, mechanism_wired=True, graph_regime_probe_passed=True
        )
        assert decision["activate"] is spec["on"], (motif, decision)
        if not spec["on"]:
            assert decision["reason"] == spec["off_reason"], (motif, decision)


def test_no_motif_names_in_gate_source():
    source = (ISSUE / "gate.py").read_text().lower()
    for name in ("wedge", "m4", "m3", "recip", "ffl"):
        assert name not in source, name


def test_mutation_condition_threshold(monkeypatch):
    sig = {
        "finite": True, "curvature_norm": 1.0, "gain": 0.1, "coverage": 0.9,
        "condition_number": 1.5, "effective_rank": 32.0,
    }
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["reason"] == "condition_number_above_max"
    monkeypatch.setattr(gate, "CONDITION_NUMBER_MAX", 100.0)
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["activate"] is True


def test_mutation_coverage_threshold(monkeypatch):
    sig = {
        "finite": True, "curvature_norm": 1.0, "gain": 0.1, "coverage": 0.2,
        "condition_number": 1.0, "effective_rank": 32.0,
    }
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["reason"] == "coverage_below_min"
    monkeypatch.setattr(gate, "COVERAGE_MIN", 0.0)
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["activate"] is True


def test_mutation_mechanism_check(monkeypatch):
    sig = {
        "finite": True, "curvature_norm": 1.0, "gain": 0.1, "coverage": 0.9,
        "condition_number": 1.0, "effective_rank": 32.0,
    }
    original = gate.should_activate

    def mutated(signal, **kwargs):
        kwargs["mechanism_wired"] = True
        return original(signal, **kwargs)

    monkeypatch.setattr(gate, "should_activate", mutated)
    assert gate.should_activate(
        sig, mechanism_wired=False, graph_regime_probe_passed=True
    )["activate"] is True


def test_mutation_effective_rank_threshold(monkeypatch):
    sig = {
        "finite": True, "curvature_norm": 1.0, "gain": 0.1, "coverage": 0.9,
        "condition_number": 1.0, "effective_rank": 1.0,
    }
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["reason"] == "effective_rank_below_min"
    monkeypatch.setattr(gate, "EFFECTIVE_RANK_MIN", 0.0)
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["activate"] is True


def test_mutation_curvature_norm_threshold(monkeypatch):
    sig = {
        "finite": True, "curvature_norm": 0.0, "gain": 0.1, "coverage": 0.9,
        "condition_number": 1.0, "effective_rank": 32.0,
    }
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["reason"] == "zero_curvature"
    monkeypatch.setattr(gate, "CURVATURE_NORM_MIN", 0.0)
    assert gate.should_activate(
        sig, mechanism_wired=True, graph_regime_probe_passed=True
    )["activate"] is True
