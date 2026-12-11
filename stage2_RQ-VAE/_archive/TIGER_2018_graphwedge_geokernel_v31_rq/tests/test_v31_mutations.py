"""Issue #918: mechanism mutation tests (5 mutations, each must be detected)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v31_wedge as K  # noqa: E402

C = np.array([-0.31871452927589417, 0.6222178339958191,
              0.6609480381011963, 0.6450862288475037])
ZERO = np.zeros(4)
B = np.random.default_rng(7).uniform(.01, 2, (41, 4))
S = np.array([1., 1.1, .9, 1.2])


def _uniform_score(blocks, sigmas, curvatures):
    b = np.asarray(blocks, float); s = np.asarray(sigmas, float); c = np.asarray(curvatures, float)
    total = float(np.abs(c).sum()); nm = K.negative_mass(c); an = K.anisotropy(c); mix = K.blend(c)
    r = (b / s.reshape(1, -1)) ** 2
    d = np.sqrt((b * b).sum(axis=1) + 1e-12)
    scale = (1 - nm) * np.quantile(d, .5) + nm * np.quantile(d, .35)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_glob = 1 - r.mean(axis=1)
    s_loc = (1.0 - r).mean(axis=1)  # mutation: uniform instead of |c|-weighted
    return s_abs / (1 + an) + .5 * s_glob + (.5 + .5 * mix) * s_loc


def test_mutation_caps_swapped_constants_detected():
    def caps(c):
        return 2.0 + 1.5 * K.negative_mass(c), 2.0 + 0.5 * float(np.tanh(K.anisotropy(c)))
    assert not np.array_equal(np.asarray(caps(C)), np.asarray(K.caps(C)))


def test_mutation_amplitude_positive_tail_uncapped_detected():
    def amplitude(z, c):
        z = np.asarray(z, float)
        u = (z - float(np.median(z))) / K.robust_scale(z)
        _, cn = K.caps(c)
        return np.maximum(u, 0.0) + cn * np.tanh(np.minimum(u, 0.0) / cn)
    z = K.score(B, S, C)
    assert not np.array_equal(amplitude(z, C), K.amplitude(z, C))


def test_mutation_zero_curvature_guard_detected():
    def kernel_value(blocks, sigmas, curvatures, gain):
        c = np.asarray(curvatures, float)
        if gain == 0.0 or np.all(c == 0.0):
            return np.full(np.asarray(blocks).shape[0], 1.0 + 1e-6)
        return K.kernel_value(blocks, sigmas, c, gain)
    assert not np.array_equal(kernel_value(B, S, ZERO, 0.0), K.kernel_value(B, S, ZERO, 0.0))


def test_mutation_uniform_local_weights_detected():
    assert not np.array_equal(_uniform_score(B, S, C), K.score(B, S, C))


def test_mutation_uniform_caps_detected():
    def caps(c):
        return 2.0, 2.0 + 1.5 * K.negative_mass(c)
    assert not np.array_equal(np.asarray(caps(C)), np.asarray(K.caps(C)))
