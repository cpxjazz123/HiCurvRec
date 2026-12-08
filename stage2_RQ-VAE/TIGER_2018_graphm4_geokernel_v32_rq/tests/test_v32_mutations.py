"""Issue #937: five v32 mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v32_m4 as K  # noqa: E402

M4 = np.array([0.06044502556324005, 0.3088015615940094,
               0.06943120062351227, 0.515109658241272])
S = np.array([0.9464207291603088, 0.9820290207862854,
              0.9730067849159241, 0.9890552759170532])
B = np.random.default_rng(3).uniform(.01, 2, (61, 4))
G = 0.11637523745540235


def _expected_v20_score():
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    scale = np.quantile(d, .50)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    w = M4 / (np.abs(M4).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    return s_abs, s_global, s_local


def test_mutation_abs_weight_nonzero_like_v31():
    s_abs, s_global, s_local = _expected_v20_score()
    aniso = np.abs(M4).std() / np.abs(M4).mean()
    mutated = s_abs / (1 + aniso) + .5 * s_global + .5 * s_local
    assert not np.allclose(mutated, K.score(B, S, M4))


def test_mutation_local_weight_halved():
    s_abs, s_global, s_local = _expected_v20_score()
    mutated = .5 * s_global + .5 * s_local
    assert not np.allclose(mutated, K.score(B, S, M4))


def test_mutation_amplitude_median_standardised():
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    mutated = np.tanh(u)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_amplitude_capped_like_v31():
    z = K.score(B, S, M4)
    u = (z - np.median(z)) / K.robust_scale(z)
    cap = 1.0825296998947869
    mutated = cap * np.tanh(np.maximum(u, 0) / cap) + cap * np.tanh(np.minimum(u, 0) / cap)
    assert not np.allclose(mutated, K.amplitude(z, M4, G))


def test_mutation_global_weight_removed():
    s_abs, s_global, s_local = _expected_v20_score()
    mutated = 1.0 * s_local
    assert not np.allclose(mutated, K.score(B, S, M4))


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, G), np.ones(len(B)))
    import pytest
    with pytest.raises(ValueError):
        K.score(B, S, zero)
