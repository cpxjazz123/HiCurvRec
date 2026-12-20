"""TDD contract tests for round-144 scale-free multigranularity relation order loss."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from tools.research import rq3_round144_geometry as G


def _one_level_pairs(fine, coarse, inter):
    return {
        1: {
            "fine": (np.asarray([fine[0]], dtype=np.int64), np.asarray([fine[1]], dtype=np.int64)),
            "coarse": (np.asarray([coarse[0]], dtype=np.int64), np.asarray([coarse[1]], dtype=np.int64)),
            "inter": (np.asarray([inter[0]], dtype=np.int64), np.asarray([inter[1]], dtype=np.int64)),
        }
    }


def test_scale_free_log_ratio_loss_matches_closed_form():
    coords = torch.tensor([[0.0], [1.0], [2.0], [5.0]], dtype=torch.float64)
    sampled = _one_level_pairs(fine=(0, 1), coarse=(0, 2), inter=(1, 3))
    loss = G.scale_free_relation_order_loss(
        coords, sampled, space="euclidean", curvature=G.CURVATURE
    )
    eps = float(G.LOG_RATIO_EPS)
    expected = F.softplus(torch.log(torch.tensor((1.0 + eps) / (2.0 + eps), dtype=torch.float64))) + F.softplus(
        torch.log(torch.tensor((2.0 + eps) / (4.0 + eps), dtype=torch.float64))
    )
    assert torch.allclose(loss, expected, atol=1e-12, rtol=0.0)


def test_scale_free_log_ratio_loss_is_scale_invariant_in_euclidean_space():
    coords = torch.tensor([[0.0], [0.15], [0.4], [1.2]], dtype=torch.float64)
    sampled = _one_level_pairs(fine=(0, 1), coarse=(0, 2), inter=(1, 3))
    base = G.scale_free_relation_order_loss(
        coords, sampled, space="euclidean", curvature=G.CURVATURE
    )
    scaled = G.scale_free_relation_order_loss(
        2.5 * coords, sampled, space="euclidean", curvature=G.CURVATURE
    )
    # With LOG_RATIO_EPS=1e-6 the ratio is scale-free up to the epsilon floor.
    assert torch.allclose(scaled, base, atol=1e-5, rtol=0.0)


def test_scale_free_log_ratio_loss_prefers_ordered_relations():
    coords = torch.tensor([[0.0], [1.0], [2.0], [5.0]], dtype=torch.float64)
    ordered = _one_level_pairs(fine=(0, 1), coarse=(0, 2), inter=(1, 3))
    reversed_pairs = _one_level_pairs(fine=(1, 3), coarse=(0, 2), inter=(0, 1))
    ordered_loss = G.scale_free_relation_order_loss(
        coords, ordered, space="euclidean", curvature=G.CURVATURE
    )
    reversed_loss = G.scale_free_relation_order_loss(
        coords, reversed_pairs, space="euclidean", curvature=G.CURVATURE
    )
    assert float(ordered_loss) < float(reversed_loss)


def test_round144_config_preserves_round143_isotropy_and_fixed_relation_weight():
    assert G.ISOTROPY_WEIGHT == 1.0
    assert G.RELATION_LOSS_WEIGHT == 1.0
    assert G.LOG_RATIO_EPS == 1e-6
    assert G.RELATION_PAIR_SAMPLES == 512
    assert set(G.GROUP_SPECS) == {"A", "B", "C", "D"}
    assert math.isclose(G.LOG_RATIO_EPS, 1e-6)
