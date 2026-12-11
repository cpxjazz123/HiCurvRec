import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import catr  # noqa: E402


def test_rank_11_promoted_with_curvature():
    query = np.linspace(-1.0, 1.0, 32)
    raw = np.repeat((-query)[None, :], 20, axis=0)
    raw[5] = query
    raw[11] = query
    candidates = [(i, -1.0 - 0.001 * i) for i in range(20)]
    out = catr.rerank(candidates, query, raw, np.array([1.0, 0.0, 0.0, 0.0]))
    order = [item for item, _ in out]
    assert len(order) == 20
    assert order.index(11) < 10


def test_dissimilar_candidate_not_promoted():
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(20, 32))
    query = raw[0]
    raw[15] = -query
    candidates = [(i, -0.01 * i) for i in range(20)]
    out = catr.rerank(candidates, query, raw, np.array([1.0, 0.0, 0.0, 0.0]))
    order = [item for item, _ in out]
    assert order.index(15) > 10
