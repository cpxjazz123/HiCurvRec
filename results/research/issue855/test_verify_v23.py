"""Issue #855 read-only acceptance test: the shared-formula and ledger evidence must pass."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
VERIFY = json.loads((OUT / "VERIFY_V23.json").read_text())
CROSS = json.loads((OUT / "LEDGER_CROSSCHECK.json").read_text())
MOTIFS = ("wedge", "m4", "m3", "recip", "ffl")


def test_single_shared_formula_reproduces_every_arm():
    for m in MOTIFS:
        v = VERIFY["motifs"][m]
        assert v["weights_vs_tree_max_abs"] == 0.0
        assert v["kernel_distribution_vs_identity_max_abs"] == 0.0
        assert v["procrustes_vs_frozen"] < 1e-6
        assert v["coords_max_abs_diff_vs_frozen"] < 1e-4
        assert v["zero_curvature_kernel_ones"] is True
        assert v["weights_positive_finite"] is True
        assert v["diagonal_zero"] is True
        if m != "ffl":
            assert v["symmetric"] is True


def test_model_files_untouched():
    assert VERIFY["model_files_matching"] == "20/20"
    names = {"wedge": "graphwedge", "m4": "graphm4", "m3": "graphm3",
             "recip": "graphrecip", "ffl": "graphffl"}
    for m in MOTIFS:
        assert all(entry["match"] for entry in VERIFY["model"][names[m]].values())


def test_ledger_and_stage4_consistent():
    assert CROSS["overall"] == "PASS"
    for key, c in CROSS["arms"].items():
        assert c["sid_sha_matches_stage2"]
        assert c["target_sha_matches_identity"]
        assert c["hits_matches_test_final"]
        assert c["checkpoint_matches"]
        assert c["stage4_verdict_pass"] and c["stage4_archive_ready"]
        assert c["r2_ledger_present"] and c["r2_sid_matches"]
        assert c["replay_reduction_match"] and c["replay_sid_chain_pass"]
