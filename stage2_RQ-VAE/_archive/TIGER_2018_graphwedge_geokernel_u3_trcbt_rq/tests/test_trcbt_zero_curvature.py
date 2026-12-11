"""Issue #1042: zero curvature returns the frozen target bitwise."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_wedge as W  # noqa: E402

KEYS = ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest")


def test_zero_curvature_is_bitwise_frozen():
    frozen = W.load_frozen()
    payload = trcbt.build_arrays(frozen, np.zeros(4))
    for key in KEYS:
        assert np.array_equal(payload[key], frozen[key]), key
    assert np.array_equal(payload["raw"], frozen["raw"])
    assert np.array_equal(payload["coords"], frozen["coords"])
