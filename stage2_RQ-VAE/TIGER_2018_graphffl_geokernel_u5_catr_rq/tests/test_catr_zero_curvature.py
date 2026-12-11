import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import catr  # noqa: E402


def _candidates(n=20):
    return [(i, -0.1 * i) for i in range(n)]


def test_zero_curvature_is_bitwise_identity():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(20, 32))
    candidates = _candidates()
    out = catr.rerank(candidates, raw[3], raw, np.zeros(4))
    assert [item for item, _ in out] == [item for item, _ in candidates]
    assert [score for _, score in out] == [score for _, score in candidates]
