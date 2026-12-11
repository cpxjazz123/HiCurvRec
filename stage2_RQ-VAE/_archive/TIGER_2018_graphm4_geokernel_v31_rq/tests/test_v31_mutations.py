"""Issue #932: five v31 mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v31_m4 as K  # noqa: E402

M4 = np.array([0.06044502556324005, 0.3088015615940094,
               0.06943120062351227, 0.515109658241272])
S = np.array([0.9464207291603088, 0.9820290207862854,
              0.9730067849159241, 0.9890552759170532])
B = np.random.default_rng(3).uniform(.01, 2, (61, 4))
G = 0.11637523745540235


def test_mutation_linear_scaling_like_v29():
    x = G / K.G_REF
    cap1, cap2 = 1.0 + x, 1.0 + 1.5 * x
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    mutated = cap1 * np.tanh(np.maximum(u, 0) / cap1) + cap2 * np.tanh(np.minimum(u, 0) / cap2)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_power_forced_to_one():
    x = G / K.G_REF
    cap1, cap2 = 1.0 + x, 1.0 + 1.5 * x
    assert not (cap1 == pytest.approx(K.caps(M4, G)[0], abs=1e-12))


def test_mutation_caps_swapped():
    cap1, cap2 = K.caps(M4, G)
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    mutated = cap2 * np.tanh(np.maximum(u, 0) / cap2) + cap1 * np.tanh(np.minimum(u, 0) / cap1)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_positive_uncapped():
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    cap1, cap2 = K.caps(M4, G)
    mutated = np.maximum(u, 0.0) + cap2 * np.tanh(np.minimum(u, 0) / cap2)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, G), np.ones(len(B)))
    with pytest.raises(ValueError):
        K.score(B, S, zero)
