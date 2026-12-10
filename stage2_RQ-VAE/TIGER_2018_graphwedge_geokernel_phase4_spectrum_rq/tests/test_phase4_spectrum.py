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


def test_gpos_keeps_phase1_valid_and_is_finite():
    t0 = K.frozen_arrays()
    ids = np.asarray(t0["item_ids"], dtype=np.int64)
    arrays, identity = K.build_target(_graph(len(ids)), ids, gain=0.01)
    assert identity["top_k"] == 8
    assert identity["valid"] == int(np.asarray(t0["valid"]).sum())
    assert np.array_equal(np.asarray(arrays["valid"]), np.asarray(t0["valid"]))
    assert np.isfinite(np.asarray(arrays["coords"])).all()
    assert identity["target_digest"] == str(arrays["content_digest"].item())
    assert identity["target_digest"] != str(t0["content_digest"].item())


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
