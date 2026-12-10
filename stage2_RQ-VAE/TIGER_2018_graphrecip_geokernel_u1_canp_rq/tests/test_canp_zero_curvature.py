"""Issue #1035 CANP unit test: zero curvature returns the frozen builder bitwise."""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))
import canp as C  # noqa: E402
import geokernel_u1_recip as W  # noqa: E402

CAL = W.load_calibration()


def _small():
    raw = CAL["raw"][:64].astype(np.float64)
    return raw, CAL["valid"][:64], CAL["curvatures"], CAL["block_scales"]


def test_zero_curvature_is_the_frozen_builder():
    raw, valid, _, scales = _small()
    graph = W.load_graph()
    ids = np.arange(graph.shape[0], dtype=np.int64)
    arrays, identity = C.build_target(graph, ids, builder=W.M.build_arrays,
                                      raw=raw, valid=valid,
                                      curvatures=np.zeros(4), block_scales=scales)
    base = W.M.build_arrays(graph, ids)
    assert identity["degenerate"] and not identity["kernel_active"]
    for key in ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest"):
        assert np.array_equal(np.asarray(arrays[key]), np.asarray(base[key])), key

