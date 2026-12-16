"""Issue #1066 mutation checks for post-hoc L3 calibration."""
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import v28_l3posthoc as V28  # noqa: E402


def _signal():
    coords = np.asarray([[0.0], [0.0], [10.0], [10.0]])
    valid = np.ones(4, dtype=bool)
    context = np.asarray([[9.0], [9.0], [1.0], [1.0]])
    V28._SIGNAL_CACHE = (None, None, coords, valid, context, valid)


def _tokens():
    return np.asarray([[1, 2, 0], [1, 2, 0], [1, 2, 1], [1, 2, 1]], dtype=np.int64)


def test_mutation_no_calibration_is_killed():
    _signal()
    out, ident = V28.calibrate_tokens(_tokens(), 0.5)
    assert ident["switched"] > 0
    assert not np.array_equal(out[:, 2], _tokens()[:, 2])


def test_mutation_l1_l2_rewrite_is_killed():
    _signal()
    tokens = _tokens()
    out, _ = V28.calibrate_tokens(tokens, 0.5)
    assert np.array_equal(out[:, :2], tokens[:, :2])


def test_mutation_non_deterministic_is_killed():
    _signal()
    a, _ = V28.calibrate_tokens(_tokens(), 0.5)
    b, _ = V28.calibrate_tokens(_tokens(), 0.5)
    assert np.array_equal(a, b)


def test_mutation_strength_zero_is_bitwise():
    _signal()
    tokens = _tokens()
    out, ident = V28.calibrate_tokens(tokens, 0.0)
    assert np.array_equal(out, tokens) and ident["switched"] == 0


def test_mutation_target_digest_is_bound():
    import geokernel_v36_recip as GK
    identity = GK.load_identity(TREE.parents[1].joinpath(*GK.IDENTITY_REL))
    assert identity["target_digest"] == "49c1d01c69f3eae544dd35c2f3a0760d9333f1f855856be0674c94fb11ee7130"
