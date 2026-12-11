"""Issue #919: five mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v32_wedge as K  # noqa: E402
import graphwedge as GW  # noqa: E402
import graphcoord as GC  # noqa: E402

C = np.array([-0.31871452927589417, 0.6222178339958191,
              0.6609480381011963, 0.6450862288475037])
S = np.array([0.8212732672691345, 0.9956994652748108,
              0.996338427066803, 0.9960859417915344])
G = 0.40509366091111926
B = np.array([[0.0, 3.0, 3.0, 3.0], [0.2, 0.4, 0.6, 0.8], [1.0, 2.0, 4.0, 8.0]])


def test_mutation_sign_dropped():
    w = np.abs(C) / np.abs(C).sum()
    mutated = np.exp(G * np.clip((w.reshape(1, -1) * np.exp(-((B / S) ** 2))).sum(1), -1, 1))
    assert not np.allclose(mutated, K.kernel_value(B, S, C, G))


def test_mutation_weights_unnormalised():
    mutated = np.exp(G * np.clip((np.abs(C).reshape(1, -1) * np.sign(C).reshape(1, -1)
                                  * np.exp(-((B / S) ** 2))).sum(1), -1, 1))
    assert not np.allclose(mutated, K.kernel_value(B, S, C, G))


def test_mutation_sigma_doubled():
    assert not np.allclose(K.kernel_value(B, 2.0 * S, C, G), K.kernel_value(B, S, C, G))


def test_mutation_clamp_to_quarter():
    s = K.signed_score(B, S, C)
    mutated = np.exp(G * np.clip(s, -0.25, 0.25))
    assert not np.allclose(mutated, K.kernel_value(B, S, C, G))


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, G), np.ones(len(B)))
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.abs(zero) / (np.abs(zero).sum() + 0.0)  # no 1e-30 epsilon: 0/0
        s = (w.reshape(1, -1) * np.sign(zero).reshape(1, -1) * np.exp(-((B / S) ** 2))).sum(1)
        bad = np.exp(G * np.clip(s, -1.0, 1.0))
    assert not np.array_equal(bad, np.ones(len(B)))
