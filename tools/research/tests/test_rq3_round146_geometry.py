"""TDD contract tests for round-146 decoupled direction-radius tangent targets."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from tools.research import rq3_round146_geometry as G


def test_round146_restores_unit_direction_and_disables_global_isotropy():
    assert G.ISOTROPY_WEIGHT == 0.0
    assert G.RELATION_LOSS_WEIGHT == 1.0
    assert G.LOG_RATIO_EPS == 1e-6
    assert G.RADIAL_MAX_NORM == 4.0
    assert G.RADIAL_INIT_RADIUS == 1.0
    assert set(G.GROUP_SPECS) == {"A", "B", "C", "D"}
    assert all(bool(spec["fuse_normalize"]) for spec in G.GROUP_SPECS.values())


def test_radial_scale_initialization_and_bounds():
    init_param = torch.tensor(
        [G.RADIAL_INIT_PARAM], dtype=torch.float64
    )
    scale = G.radial_scale_from_param(init_param)
    assert torch.allclose(scale, torch.ones_like(scale), atol=1e-12, rtol=0.0)
    assert math.isclose(
        G.RADIAL_INIT_PARAM,
        math.log(1.0 / 3.0),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    extreme = G.radial_scale_from_param(
        torch.tensor([-100.0, 100.0], dtype=torch.float64)
    )
    assert 0.0 < float(extreme[0]) < float(extreme[1]) <= 4.0


def test_decoupled_coordinates_preserve_direction_and_vary_norm():
    directions = torch.tensor(
        [[3.0, 4.0], [-1.0, 2.0]], dtype=torch.float64
    )
    directions = F.normalize(directions, p=2, dim=-1)
    params = torch.tensor(
        [[G.RADIAL_INIT_PARAM - 0.8], [G.RADIAL_INIT_PARAM + 0.4]],
        dtype=torch.float64,
    )
    valid = torch.tensor([True, True])
    coords = G.decoupled_tangent_coordinates(
        directions, params, valid
    )
    expected_scales = G.radial_scale_from_param(params)
    assert torch.allclose(
        coords.norm(dim=-1, keepdim=True), expected_scales, atol=1e-12, rtol=0.0
    )
    assert not torch.allclose(
        coords.norm(dim=-1), torch.ones(2, dtype=torch.float64)
    )
    assert torch.allclose(
        F.normalize(coords, p=2, dim=-1), directions, atol=1e-12, rtol=0.0
    )


def test_decoupled_coordinates_zero_out_invalid_rows():
    directions = torch.ones(2, 3, dtype=torch.float32)
    params = torch.ones(2, 1, dtype=torch.float32) * G.RADIAL_INIT_PARAM
    valid = torch.tensor([True, False])
    coords = G.decoupled_tangent_coordinates(directions, params, valid)
    assert torch.all(coords[1] == 0.0)
    assert torch.all(coords[0] != 0.0)


def test_round146_keeps_scale_free_relation_order_loss():
    coords = torch.tensor([[0.0], [1.0], [2.0], [5.0]], dtype=torch.float64)
    sampled = {
        1: {
            "fine": (np.asarray([0], dtype=np.int64), np.asarray([1], dtype=np.int64)),
            "coarse": (np.asarray([0], dtype=np.int64), np.asarray([2], dtype=np.int64)),
            "inter": (np.asarray([1], dtype=np.int64), np.asarray([3], dtype=np.int64)),
        }
    }
    loss = G.scale_free_relation_order_loss(
        coords, sampled, space="euclidean", curvature=G.CURVATURE
    )
    assert torch.isfinite(loss)
    assert float(loss) > 0.0
