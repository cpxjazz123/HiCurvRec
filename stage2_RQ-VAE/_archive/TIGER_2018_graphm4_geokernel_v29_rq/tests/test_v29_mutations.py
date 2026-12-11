"""Issue #929: five v29 mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v29_m4 as K  # noqa: E402

M4 = np.array([0.06044502556324005, 0.3088015615940094,
               0.06943120062351227, 0.515109658241272])
S = np.array([0.9464207291603088, 0.9820290207862854,
              0.9730067849159241, 0.9890552759170532])
B = np.random.default_rng(3).uniform(.01, 2, (61, 4))
G = 0.11637523745540235


def test_mutation_fixed_bases_like_v28():
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    mutated = 2.0 * np.tanh(np.maximum(u, 0) / 2.0) + 2.5 * np.tanh(np.minimum(u, 0) / 2.5)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_gain_ignored_in_caps():
    cap1, cap2 = K.caps(M4, G)
    mutated = 2.0 * (cap1 / 2.0) * np.tanh(np.maximum((z := K.score(B, S, M4)) - np.median(z), 0) / 2.0) \
        + 2.5 * (cap2 / 2.5) * np.tanh(np.minimum(z - np.median(z), 0) / 2.5)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_cap_slope_swapped():
    cap1, cap2 = K.caps(M4, G)
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    mutated = cap2 * np.tanh(np.maximum(u, 0) / cap2) + cap1 * np.tanh(np.minimum(u, 0) / cap1)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_amplitude_positive_uncapped():
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    cap1, cap2 = K.caps(M4, G)
    mutated = np.maximum(u, 0.0) + cap2 * np.tanh(np.minimum(u, 0) / cap2)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, G), np.ones(len(B)))
    # without the short-circuit the mutation reaches score() and raises: that is
    # the detectable failure mode, not a silent identity kernel.
    with pytest.raises(ValueError):
        K.score(B, S, zero)
