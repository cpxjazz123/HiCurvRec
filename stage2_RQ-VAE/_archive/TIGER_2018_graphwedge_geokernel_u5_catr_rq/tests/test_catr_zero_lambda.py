import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import catr  # noqa: E402


def test_zero_lambda_is_bitwise_identity():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(20, 32))
    candidates = [(i, -0.1 * i) for i in range(20)]
    out = catr.rerank(candidates, raw[0], raw, np.array([1.0, 0.0, 0.0, 0.0]), lam=0.0)
    assert [(i, s) for i, s in out] == candidates
