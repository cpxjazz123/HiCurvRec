"""Issue #948: alpha-gated centering behaviour and the frozen zero-curvature path."""
import sys
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v33_m3 as K  # noqa: E402

M3 = np.array([0.591745913028717, 0.5432589650154114,
               0.5109094381332397, 0.3813362121582031])
MIXED = np.array([-0.9, 0.4, 0.2, 0.1])  # negative mass -> alpha > 0
SIGMAS = np.array([0.4207749963815035, 0.36430689174356956,
                   0.35865562373068344, 0.3578291279973031])
B = np.random.default_rng(7).uniform(.01, 2, (97, 4))
G = 0.16092168717454267


def _v23_amplitude(z, c, g):
    alpha = K.asymmetry(c); gate = K.effective_local_gate(c); w = K.score_transition(c)
    z_bal = z - alpha * float(np.quantile(z, 0.5))
    u = z_bal / K.robust_scale(z_bal)
    cap = K.balanced_cap(g)
    f_bal = cap * u / (cap + np.abs(u) + 1e-30)
    f_blend = (1 - w) * f_bal + w * np.tanh(z)
    amp_bal = (1 - gate) * f_blend + gate * np.tanh(z)
    m_asym = np.clip(K.AFFINE_INTERCEPT + K.AFFINE_SLOPE * z, K.ENVELOPE_LO, K.ENVELOPE_HI)
    return (1 - alpha) * amp_bal + alpha * m_asym


def _uncentred_amplitude(z, c, g):
    """v23 at alpha=0: balanced branch without subtracting q50(z)."""
    cap = K.balanced_cap(g)
    u = z / K.robust_scale(z)
    return cap * u / (cap + np.abs(u) + 1e-30)


def test_alpha_zero_does_not_centre():
    z = K.score(B, SIGMAS, M3)
    assert K.asymmetry(M3) == 0.0
    assert np.array_equal(K.amplitude(z, M3, G), _uncentred_amplitude(z, M3, G))


def test_alpha_positive_centres_the_balanced_branch():
    z = K.score(B, SIGMAS, MIXED)
    alpha = K.asymmetry(MIXED)
    assert 0.0 < alpha < 1.0
    centred = _v23_amplitude(z, MIXED, G)
    assert np.array_equal(K.amplitude(z, MIXED, G), centred)
    uncentred = _uncentred_amplitude(z, MIXED, G)
    assert not np.allclose(K.amplitude(z, MIXED, G), uncentred)


def test_alpha_zero_kernel_is_bitwise_the_v23_formula():
    k = K.kernel_value(B, SIGMAS, M3, G)
    expected = np.exp(np.clip(G * _uncentred_amplitude(K.score(B, SIGMAS, M3), M3, G), -50, 50))
    assert np.array_equal(k, expected)


def test_centering_changes_the_kernel_when_alpha_is_positive():
    k = K.kernel_value(B, SIGMAS, MIXED, G)
    centred_z = K.score(B, SIGMAS, MIXED)
    alternative = np.exp(np.clip(G * _uncentred_amplitude(centred_z, MIXED, G), -50, 50))
    assert not np.allclose(k, alternative)
