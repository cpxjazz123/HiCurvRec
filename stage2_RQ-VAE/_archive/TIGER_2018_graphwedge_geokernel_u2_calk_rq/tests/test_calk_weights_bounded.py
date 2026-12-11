"""Issue #1039: CALK weights are bounded, positive and mean one on valid rows."""
import sys
from pathlib import Path
import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import calk  # noqa: E402

rng = np.random.default_rng(13)
raw = rng.standard_normal((128, 32))
scales = np.array([1.0, 0.7, 1.5, 0.4])
valid = np.ones(128, dtype=bool)
valid[:8] = False
CASES = {
    "all_positive": np.array([0.3, 0.6, 0.2, 0.9]),
    "all_negative": np.array([-0.3, -0.6, -0.2, -0.9]),
    "mixed": np.array([0.7, -0.4, 0.2, -1.1]),
    "near_zero": np.array([1e-7, -2e-7, 3e-8, -1e-8]),
}


def test_weights_bounded_mean_one_and_non_degenerate():
    for name, c in CASES.items():
        w, degenerate = calk.weights_from_arrays(raw, c, scales, valid)
        assert not degenerate, name
        assert np.isfinite(w).all(), name
        assert w.min() >= calk.W_MIN - 1e-12, name
        assert w.max() <= calk.W_MAX + 1e-12, name
        assert abs(float(w[valid].mean()) - 1.0) < 1e-9, name
        assert len(np.unique(w[valid])) > 1, name
