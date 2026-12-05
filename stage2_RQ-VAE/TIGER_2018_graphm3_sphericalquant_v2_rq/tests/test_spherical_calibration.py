"""Issue #678: positive-closure calibration and activation tests."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import layers, spherical


def _cfg(c=0.05):
    from types import SimpleNamespace
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0,
                           sk_iters=-1, spherical_c=c)


def test_high_closure_takes_cmax_and_low_closure_takes_cmin():
    assert spherical.calibrate_c(1.0) == 0.05
    assert spherical.calibrate_c(0.0) == 0.01
    assert spherical.calibrate_c(-0.4) == 0.01
    assert spherical.calibrate_c(0.4290848290232162) == 0.05


def test_official_c_is_positive_and_layers_are_spherical():
    cfg = _cfg(0.05)
    rq = layers.RQLayer(cfg)
    assert all(type(layer) is layers.SphericalVQLayer for layer in rq.vq_layers)
    assert spherical.calibrate_c(0.4290848290232162) > 0.0


def test_explicit_zero_curvature_still_selects_frozen_layer():
    rq = layers.RQLayer(_cfg(0.0))
    assert all(type(layer) is layers.VQLayer for layer in rq.vq_layers)


def test_spherical_and_euclidean_assignment_differ_on_a_constructed_sample():
    torch.manual_seed(0)
    spherical_layer = layers.SphericalVQLayer(4, 2, 0.25, -1.0, -1, 0.05)
    euclidean_layer = layers.VQLayer(4, 2, 0.25, -1.0, -1)
    with torch.no_grad():
        weights = torch.tensor([[1.0, 0.0], [0.2, 0.0], [0.0, 1.0], [0.0, 0.2]])
        spherical_layer.embed.weight.copy_(weights)
        euclidean_layer.embed.weight.copy_(weights)
    x = torch.tensor([[0.25, 0.0], [0.0, 0.25]])
    assert not torch.equal(spherical_layer._distances(x).argmin(dim=1),
                           euclidean_layer._distances(x).argmin(dim=1))
