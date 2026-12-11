"""Issue #1016 same-target candidate: frozen g=0 equality and active g>0 kernel."""
import sys
from pathlib import Path
import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v22_wedge as K  # noqa: E402
import graphwedge as M  # noqa: E402

FROZEN = ROOT / "results/research/issue501/motif_wedge_coords.npz"


def _graph():
    return M.load_undirected(ROOT / "assets/behavior_graph_2018/undirected.npz")


def _frozen():
    with np.load(FROZEN, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def test_g0_returns_frozen_target_bitwise():
    ref = _frozen()
    ids = np.asarray(ref["item_ids"], dtype=np.int64)
    cal = K.load_calibration()
    arrays, identity = K.build_target(_graph(), ids, calibration=cal, gain=0.0)
    assert identity["target_digest"] == str(ref["content_digest"].item())
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids"):
        assert np.array_equal(np.asarray(arrays[key]), np.asarray(ref[key])), key
    assert identity["kernel_weight_all_one"] and not identity["kernel_active"]


def test_g0_matches_zero_curvature_branch():
    ref = _frozen(); ids = np.asarray(ref["item_ids"], dtype=np.int64)
    cal = K.load_calibration()
    arrays_a, id_a = K.build_target(_graph(), ids, calibration=cal, gain=0.0)
    cal0 = dict(cal); cal0["curvatures"] = np.zeros_like(np.asarray(cal["curvatures"]))
    arrays_b, id_b = K.build_target(_graph(), ids, calibration=cal0, gain=0.25)
    assert id_a["target_digest"] == id_b["target_digest"]
    assert np.array_equal(np.asarray(arrays_a["coords"]), np.asarray(arrays_b["coords"]))


def test_positive_gain_activates_a_bounded_kernel():
    ref = _frozen(); ids = np.asarray(ref["item_ids"], dtype=np.int64)
    arrays, identity = K.build_target(_graph(), ids, calibration=K.load_calibration(), gain=0.01)
    assert identity["kernel_active"] and not identity["kernel_weight_all_one"]
    assert identity["kernel_min"] > 0 and identity["kernel_max"] < 1e6
    assert identity["kernel_min"] < 1.0 < identity["kernel_max"]
    assert np.all(np.isfinite(np.asarray(arrays["coords"])))
    assert identity["target_digest"] == str(arrays["content_digest"].item())


def test_model_files_byte_identical_to_phase1_source():
    source = ROOT / "stage2_RQ-VAE" / "euclidean_5motif/TIGER_2018_graphwedge_singlecard_calib_rq"
    for rel in ("__init__.py", "layers.py", "model.py", "utils.py"):
        assert (TREE / "model" / rel).read_bytes() == (source / "model" / rel).read_bytes(), rel
