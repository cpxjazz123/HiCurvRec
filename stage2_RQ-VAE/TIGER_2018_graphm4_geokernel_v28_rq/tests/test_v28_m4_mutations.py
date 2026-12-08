"""Issue #927: five v28 mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import geokernel_v28_m4 as K  # noqa: E402

G4 = np.array([0.06044502556324005, 0.3088015615940094,
               0.06943120062351227, 0.515109658241272])
S = np.array([0.9464207291603088, 0.9820290207862854,
              0.9730067849159241, 0.9890552759170532])
B = np.random.default_rng(3).uniform(.01, 2, (61, 4))
GAIN = 0.11637523745540235


def test_mutation_caps_constants():
    cap_pos, cap_neg = K.caps(G4)
    mutated_pos, mutated_neg = 2.5 + 0.5 * np.tanh(K.anisotropy(G4)), 1.5 + 1.5 * K.negative_mass(G4)
    z = K.score(B, S, G4)
    u = (z - np.median(z)) / K.robust_scale(z)
    mutated = mutated_pos * np.tanh(np.maximum(u, 0) / mutated_pos) \
        + mutated_neg * np.tanh(np.minimum(u, 0) / mutated_neg)
    assert not np.allclose(mutated, K.amplitude(z, G4))


def test_mutation_positive_uncapped():
    z = K.score(B, S, G4)
    u = (z - np.median(z)) / K.robust_scale(z)
    cap_pos, cap_neg = K.caps(G4)
    mutated = np.maximum(u, 0.0) + cap_neg * np.tanh(np.minimum(u, 0) / cap_neg)
    assert not np.allclose(mutated, K.amplitude(z, G4))


def test_mutation_score_drops_global_term():
    mutated = K.score(B, S, G4)
    # recompute the same formula minus the 0.5*s_global term
    total = np.abs(G4).sum()
    aniso = np.abs(G4).std() / np.abs(G4).mean()
    nm = np.clip(-G4, 0, None).sum() / (total + 1e-30)
    mix = np.tanh(2.0 * nm)
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    scale = (1 - nm) * np.quantile(d, .50) + nm * np.quantile(d, .35)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    w_loc = np.abs(G4) / (total + 1e-30)
    s_loc = (w_loc.reshape(1, -1) * (1 - r)).sum(axis=1)
    expected = s_abs / (1 + aniso) + (0.5 + 0.5 * mix) * s_loc
    assert not np.allclose(mutated, expected)


def test_mutation_local_weights_uniform():
    total = np.abs(G4).sum()
    aniso = np.abs(G4).std() / np.abs(G4).mean()
    nm = np.clip(-G4, 0, None).sum() / (total + 1e-30)
    mix = np.tanh(2.0 * nm)
    r = (B / S.reshape(1, -1)) ** 2
    d = np.sqrt((B * B).sum(axis=1) + 1e-12)
    scale = (1 - nm) * np.quantile(d, .50) + nm * np.quantile(d, .35)
    s_abs = 1 - (d / (scale + 1e-12)) ** 2
    s_global = 1 - r.mean(axis=1)
    s_loc_uniform = (0.25 * (1 - r)).sum(axis=1)
    mutated = s_abs / (1 + aniso) + 0.5 * s_global + (0.5 + 0.5 * mix) * s_loc_uniform
    assert not np.allclose(mutated, K.score(B, S, G4))


def test_mutation_zero_curvature_guard_removed():
    zero = np.zeros(4)
    assert np.array_equal(K.kernel_value(B, S, zero, GAIN), np.ones(len(B)))
    with np.errstate(invalid="ignore", divide="ignore"):
        nm = np.clip(-zero, 0, None).sum() / (np.abs(zero).sum() + 1e-30)
        bad = np.full(len(B), np.nan + nm)
    assert not np.array_equal(bad, np.ones(len(B)))
