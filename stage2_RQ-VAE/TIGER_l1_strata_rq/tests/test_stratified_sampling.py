"""Issue #288 R05: the deterministic known-answer tests for the pattern-stratified sampler."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from pair_rank_loss import PairIndex


def _index(pattern):
    n = len(pattern)
    return PairIndex(centre=list(range(n)), pos_b=list(range(n)), pos_c=list(range(n)),
                     neg_d=list(range(n)), neg_e=list(range(n)),
                     pos_curvature=[1.0] * n, neg_curvature=[0.0] * n,
                     is_holdout=[False] * n, pattern=pattern)


def test_the_stratified_sample_covers_every_pattern():
    # the pattern 0: 20 groups, the pattern 1: 5, the pattern 2: 1 (an 20x imbalance like the #274 index)
    index = _index([0] * 20 + [1] * 5 + [2] * 1)
    rng = np.random.default_rng(0)
    sample = index.sample(rng, 6)
    patterns = set(index.pattern[sample].tolist())
    assert patterns == {0, 1, 2}
    # the count is bounded by the requested number and by the pool sizes
    assert sample.size <= 6
    assert np.array_equal(sample, np.sort(sample))


def test_the_stratified_sample_is_deterministic():
    index = _index([0] * 20 + [1] * 5 + [2] * 1)
    first = index.sample(np.random.default_rng(7), 9)
    second = index.sample(np.random.default_rng(7), 9)
    assert np.array_equal(first, second)


def test_a_large_request_returns_all_training_groups():
    index = _index([0] * 4 + [1] * 2)
    assert np.array_equal(index.sample(np.random.default_rng(0), 100), index.train_groups)


def test_the_holdout_groups_never_enter_the_sample():
    index = PairIndex(centre=list(range(8)), pos_b=list(range(8)), pos_c=list(range(8)),
                      neg_d=list(range(8)), neg_e=list(range(8)), pos_curvature=[1.0] * 8,
                      neg_curvature=[0.0] * 8, is_holdout=[False] * 4 + [True] * 4,
                      pattern=[0] * 8)
    for _ in range(5):
        sample = index.sample(np.random.default_rng(1), 3)
        assert set(sample.tolist()).issubset(set(range(4)))
