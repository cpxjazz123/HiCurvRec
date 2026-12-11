"""Issue #1042: gamma=0 returns the frozen target bitwise."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_recip as W  # noqa: E402

KEYS = ("raw", "coords", "mu", "sd", "valid", "item_ids", "content_digest")


def test_zero_gamma_is_bitwise_frozen():
    frozen = W.load_frozen()
    payload = trcbt.build_arrays(frozen, np.array([0.4, -0.9, 0.2, 1.1]), gamma=0.0)
    for key in KEYS:
        assert np.array_equal(payload[key], frozen[key]), key
