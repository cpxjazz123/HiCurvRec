import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import catr  # noqa: E402


def test_kernel_positive_bounded_finite():
    rng = np.random.default_rng(2)
    q = rng.normal(size=32)
    x = rng.normal(size=(32, 32))
    for c in ([0.5] * 4, [-0.5] * 4, [0.5, -0.5, 0.25, -0.1], [0.0] * 4):
        kappa = catr.curvature_gain(c)
        assert 0.0 <= kappa < 1.0
        for candidate in x:
            value = catr.curvature_kernel(q, candidate, c)
            assert np.isfinite(value) and value > 0.0
            assert value <= np.exp(kappa * catr.GAMMA) + 1e-12
    scores = catr.zscore([0.0] * 5)
    assert np.all(scores == 0.0)
