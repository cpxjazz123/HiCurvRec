"""Issue #955: six v36 reciprocal-shape mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v36_recip as K  # noqa: E402

MIXED = np.array([-0.9943333268165588, -0.994149923324585,
                  0.4974428117275238, 0.18547070026397705])
S = np.array([3.177485666396396, 1.7358658766724928,
              0.42852012067859335, 0.49401424002267824])
B = np.random.default_rng(3).uniform(.01, 2, (61, 4))
G = 0.46827845433839166


def _z():
    return K.score(B, S, MIXED)


def test_mutation_w_forced_to_zero():
    z = _z()
    cap = K.balanced_cap(G)
    u = z / K.robust_scale(z)
    mutated = cap * u / (cap + np.abs(u) + 1e-30)
    assert not np.allclose(mutated, K.amplitude(z, MIXED, G))


def test_mutation_abs_weight_reintroduced():
    z = _z()
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    s_abs = 1 - (d / np.quantile(d, .50)) ** 2
    s_global = 1 - r.mean(axis=1)
    w = MIXED / (np.abs(MIXED).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    aniso = np.abs(MIXED).std() / np.abs(MIXED).mean()
    mutated = s_abs / (1 + aniso) + .5 * s_global + 1.0 * s_local
    assert not np.allclose(mutated, z)


def test_mutation_local_weight_halved():
    z = _z()
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    s_abs = 1 - (d / np.quantile(d, .50)) ** 2
    s_global = 1 - r.mean(axis=1)
    w = MIXED / (np.abs(MIXED).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    mutated = 0.0 * s_abs + .5 * s_global + .5 * s_local
    assert not np.allclose(mutated, z)


def test_mutation_amplitude_centred():
    z = _z()
    shift = z - np.quantile(z, .5)
    assert not np.allclose(np.tanh(shift), K.amplitude(z, MIXED, G))


def test_mutation_amplitude_sign_flipped():
    z = _z()
    assert not np.allclose(-np.tanh(z), K.amplitude(z, MIXED, G))


def test_mutation_global_weight_removed():
    z = _z()
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    s_abs = 1 - (d / np.quantile(d, .50)) ** 2
    w = MIXED / (np.abs(MIXED).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    mutated = 0.0 * s_abs + 1.0 * s_local
    assert not np.allclose(mutated, z)


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, G), np.ones(len(B)))
    import pytest
    with pytest.raises(ValueError):
        K.score(B, S, zero)
