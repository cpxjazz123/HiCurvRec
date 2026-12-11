"""Issue #1042: block scales are bounded and finite for all curvature signs."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import trcbt  # noqa: E402

CASES = {
    "all_positive": np.array([0.3, 0.6, 0.2, 0.9]),
    "all_negative": np.array([-0.3, -0.6, -0.2, -0.9]),
    "mixed": np.array([0.7, -0.4, 0.2, -1.1]),
    "near_zero": np.array([1e-7, -2e-7, 3e-8, -1e-8]),
}


def test_scales_bounded_and_finite():
    lo, hi = np.exp(-trcbt.L_MAX), np.exp(trcbt.L_MAX)
    for name, c in CASES.items():
        s = trcbt.scales(c)
        log_s = trcbt.log_scales(c)
        assert np.isfinite(s).all(), name
        assert (s >= lo - 1e-12).all() and (s <= hi + 1e-12).all(), name
        assert (np.abs(log_s) <= trcbt.L_MAX + 1e-12).all(), name
