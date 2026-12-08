"""Issue #947: six v33 mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v33_m3 as K  # noqa: E402

M3 = np.array([0.591745913028717, 0.5432589650154114,
               0.5109094381332397, 0.3813362121582031])
S = np.array([0.4207749963815035, 0.36430689174356956,
              0.35865562373068344, 0.3578291279973031])
B = np.random.default_rng(3).uniform(.01, 2, (61, 4))
G = 0.16092168717454267


def _z():
    return K.score(B, S, M3)


def test_mutation_median_centering_forced_like_the_v20_shell():
    z = _z()
    u = (z - np.median(z)) / K.robust_scale(z - np.median(z))
    cap = K.balanced_cap(G)
    mutated = cap * u / (cap + np.abs(u) + 1e-30)
    assert not np.allclose(mutated, K.amplitude(z, M3, G))


def test_mutation_abs_weight_dropped_to_the_m4_shape():
    z = K.score(B, S, M3)
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    s_abs = 1 - (d / np.quantile(d, .50)) ** 2
    s_global = 1 - r.mean(axis=1)
    w = M3 / (np.abs(M3).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    mutated = 0.0 * s_abs + .5 * s_global + 1.0 * s_local
    assert not np.allclose(mutated, z)


def test_mutation_local_weight_promoted_to_one():
    z = K.score(B, S, M3)
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    s_abs = 1 - (d / np.quantile(d, .50)) ** 2
    s_global = 1 - r.mean(axis=1)
    w = M3 / (np.abs(M3).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    mutated = 2.0 * s_abs + .5 * s_global + 1.0 * s_local
    assert not np.allclose(mutated, z)


def test_mutation_amplitude_switched_to_tanh():
    z = _z()
    assert not np.allclose(np.tanh(z), K.amplitude(z, M3, G))


def test_mutation_balanced_cap_ignored():
    z = _z()
    assert not np.allclose(z, K.amplitude(z, M3, G))


def test_mutation_global_weight_removed():
    z = K.score(B, S, M3)
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    s_abs = 1 - (d / np.quantile(d, .50)) ** 2
    w = M3 / (np.abs(M3).sum() + 1e-30)
    s_local = (w.reshape(1, -1) * (1 - r)).sum(axis=1)
    mutated = 2.0 * s_abs + .2 * s_local
    assert not np.allclose(mutated, z)


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, G), np.ones(len(B)))
    with pytest.raises(ValueError):
        K.score(B, S, zero)
