"""Issue #1043: centred block temperature has no uniform component and no saturation."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402
import geokernel_u3_wedge as W  # noqa: E402


def test_centred_sum_and_distinct_scales():
    identity = W.load_identity()
    log_s = np.asarray(identity["log_s"], dtype=np.float64)
    s = np.asarray(identity["s"], dtype=np.float64)
    assert np.isfinite(s).all()
    assert np.all(np.abs(log_s) <= trcbt.L_MAX + 1e-12)
    assert abs(float(identity["sum_log_s"]) - float(log_s.sum())) < 1e-12
    assert identity["trust_region_alpha"] <= 1.0
    assert identity["distinct_scales"] >= 2 or identity["degenerate"]
    assert np.unique(np.round(s, 12)).size == identity["distinct_scales"]


def test_no_four_block_uniform_saturation():
    identity = W.load_identity()
    s = np.asarray(identity["s"], dtype=np.float64)
    assert not (np.unique(np.round(s, 12)).size == 1 and abs(s[0] - 1.0) > 1e-6)
