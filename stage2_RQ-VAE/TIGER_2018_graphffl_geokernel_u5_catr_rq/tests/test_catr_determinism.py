import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import catr  # noqa: E402


def test_same_trace_twice_bitwise_identical():
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(20, 32))
    candidates = [(i, -0.01 * i) for i in range(20)]
    c = np.array([0.4, -0.3, 0.2, 0.1])
    first = catr.rerank(candidates, raw[7], raw, c)
    second = catr.rerank(candidates, raw[7], raw, c)
    assert first == second
