"""Issue #1066: post-hoc L3 calibration must leave L1/L2 and g=0 bitwise."""
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
ROOT = TREE.parents[1]
sys.path.insert(0, str(TREE))

import v28_l3posthoc as V28  # noqa: E402


def _install_signal():
    # 8 items, one L2 bucket; two L3 codes with distinct target centroids.
    coords = np.asarray([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
                         [10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
    valid = np.ones(8, dtype=bool)
    context = np.asarray([[9.0, 0.0], [9.0, 0.0], [9.0, 0.0], [9.0, 0.0],
                          [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    ctx_valid = np.ones(8, dtype=bool)
    V28._SIGNAL_CACHE = (None, None, coords, valid, context, ctx_valid)


def _tokens():
    return np.asarray([[7, 9, 0], [7, 9, 0], [7, 9, 0], [7, 9, 0],
                       [7, 9, 1], [7, 9, 1], [7, 9, 1], [7, 9, 1]], dtype=np.int64)


def test_g0_is_bitwise():
    _install_signal()
    tokens = _tokens()
    out, ident = V28.calibrate_tokens(tokens, 0.0)
    assert np.array_equal(out, tokens)
    assert ident["switched"] == 0


def test_l1_l2_are_never_changed():
    _install_signal()
    tokens = _tokens()
    out, _ = V28.calibrate_tokens(tokens, 0.5)
    assert np.array_equal(out[:, :2], tokens[:, :2])
    assert out[:, 2].tolist() != tokens[:, 2].tolist()


def test_calibration_is_deterministic():
    _install_signal()
    tokens = _tokens()
    out1, ident1 = V28.calibrate_tokens(tokens, 0.5)
    out2, ident2 = V28.calibrate_tokens(tokens, 0.5)
    assert np.array_equal(out1, out2)
    assert ident1["token_fingerprint"] == ident2["token_fingerprint"]


def test_target_digest_still_frozen():
    import geokernel_v36_recip as GK
    identity = GK.load_identity(ROOT.joinpath(*GK.IDENTITY_REL))
    with np.load(ROOT.joinpath(*GK.TARGET_REL), allow_pickle=False) as data:
        digest = str(np.asarray(data["content_digest"]).item())
    assert identity["target_digest"] == digest
