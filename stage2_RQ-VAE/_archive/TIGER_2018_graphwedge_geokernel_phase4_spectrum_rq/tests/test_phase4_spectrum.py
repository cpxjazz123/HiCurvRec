"""Issue #1025 Phase 4 spectrum: frozen g=0 and top-k/residual g>0."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import geokernel_phase4_spectrum as K  # noqa: E402


def _graph(n):
    return sparse.eye(n, format="csr")


def test_g0_returns_frozen_target_bitwise():
    t0 = K.frozen_arrays()
    ids = np.asarray(t0["item_ids"], dtype=np.int64)
    arrays, identity = K.build_target(_graph(len(ids)), ids, gain=0.0)
    assert identity["target_digest"] == str(t0["content_digest"].item())
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(arrays[key]), np.asarray(t0[key])), key


def test_gpos_uses_calibrated_gain_and_phase1_valid():
    t0 = K.frozen_arrays()
    ids = np.asarray(t0["item_ids"], dtype=np.int64)
    arrays, identity = K.build_target(_graph(len(ids)), ids, gain=0.01)
    assert identity["top_k"] == 8
    assert identity["tk_gain_source"] == "phase3_calibration"
    assert identity["tk_gain"] is not None and identity["tk_gain"] != 0.01
    valid = np.asarray(t0["valid"], dtype=bool)
    assert identity["valid"] == int(valid.sum())
    assert np.array_equal(np.asarray(arrays["valid"]), np.asarray(t0["valid"]))
    assert np.isfinite(np.asarray(arrays["coords"])[valid]).all()
    assert identity["target_digest"] == str(arrays["content_digest"].item())
    assert identity["target_digest"] != str(t0["content_digest"].item())
    # every Phase 1 valid row is defined in the calibrated Tk (fallback copies T0 there)
    tk = K._load(K.ROOT.joinpath(*K.TK_REL))
    assert np.isfinite(np.asarray(tk["raw"], dtype=np.float64)[valid]).all()
    assert int(np.asarray(tk["fallback_rows"]).item()) == int(identity["fallback_rows"])


def test_projection_and_residual_are_both_nonzero():
    t0 = K.frozen_arrays(); ids = np.asarray(t0["item_ids"], dtype=np.int64)
    _, identity = K.build_target(_graph(len(ids)), ids, gain=0.01)
    assert identity["projected_frobenius"] > 0
    assert identity["residual_frobenius"] > 0
    assert len(identity["singular_values_top10"]) == 10


def test_mechanism_has_no_motif_branch():
    source = (TREE / "geokernel_phase4_spectrum.py").read_text()
    assert "TOP_K = 8" in source
    assert "if motif" not in source


def test_model_files_byte_identical_to_phase1_source():
    source = ROOT / "stage2_RQ-VAE" / "graphcoord/TIGER_2018_graphwedge_rq"
    for rel in ("__init__.py", "layers.py", "model.py", "utils.py"):
        assert (TREE / "model" / rel).read_bytes() == (source / "model" / rel).read_bytes(), rel


def test_target_loads_through_the_phase1_target_class():
    """The trainer constructs its motif target class, so the saved file must pass it."""
    import importlib
    cls = "WedgeTarget"
    module = importlib.import_module("graphwedge")
    target = getattr(module, cls)(K.ROOT.joinpath(*K.TARGET_REL))
    assert target.seed == 42 and target.rank == 32
    assert target.digest == K.load_identity()["target_digest"]
