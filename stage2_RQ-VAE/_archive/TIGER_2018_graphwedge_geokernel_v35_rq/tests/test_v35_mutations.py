"""Issue #924: five mechanism mutations, each must be detected."""
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import geokernel_v35_wedge as K  # noqa: E402

C = np.array([-0.31871452927589417, 0.6222178339958191,
              0.6609480381011963, 0.6450862288475037])
S = np.array([0.8212732672691345, 0.9956994652748108,
              0.996338427066803, 0.9960859417915344])
G = 1.0
L = np.log(1.706)
B = np.array([[0.0, 50.0, 50.0, 50.0], [50.0, 0.0, 50.0, 50.0],
              [1.0, 2.0, 4.0, 8.0]])


def test_mutation_group_difference_becomes_sum():
    sp, sn, rp, rn = K.group_scores(B, S, C)
    mutated = sp / np.sqrt(np.mean(sp * sp)) + sn / np.sqrt(np.mean(sn * sn))
    assert not np.allclose(mutated, K.signed_balanced_score(B, S, C))


def test_mutation_group_weights_one_hot():
    # within-group sums stay 1 so the RMS normalisation cannot cancel the change;
    # random blocks make several blocks contribute, exposing the weight shape.
    rng = np.random.default_rng(5)
    b = rng.uniform(0.0, 2.0, (61, 4))
    phi = np.exp(-((b / S) ** 2))
    first_pos = int(np.flatnonzero(C > 0)[0])
    wp = np.zeros(4); wp[first_pos] = 1.0
    wn = np.zeros(4); wn[int(np.flatnonzero(C < 0)[0])] = 1.0
    sp = (wp.reshape(1, -1) * phi).sum(1)
    sn = (wn.reshape(1, -1) * phi).sum(1)
    mutated = sp / np.sqrt(np.mean(sp * sp)) - sn / np.sqrt(np.mean(sn * sn))
    assert not np.allclose(mutated, K.signed_balanced_score(b, S, C))


def test_mutation_sigma_doubled():
    assert not np.allclose(K.kernel_value(B, 2.0 * S, C, G), K.kernel_value(B, S, C, G))


def test_mutation_group_rms_removed():
    phi = np.exp(-((B / S) ** 2))
    wp = np.where(C > 0, np.abs(C) / np.abs(C[C > 0]).sum(), 0.0)
    wn = np.where(C < 0, np.abs(C) / np.abs(C[C < 0]).sum(), 0.0)
    sp = (wp.reshape(1, -1) * phi).sum(1)
    sn = (wn.reshape(1, -1) * phi).sum(1)
    mutated = np.exp(L * np.tanh(G * (sp - sn) / L))
    assert not np.allclose(mutated, K.kernel_value(B, S, C, G))


def test_mutation_saturation_removed():
    s = K.signed_balanced_score(B, S, C)
    mutated = np.exp(G * s)
    assert not np.allclose(mutated, K.kernel_value(B, S, C, G))
