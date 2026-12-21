"""TDD contract tests for round-149 relation-only radial stop-gradient."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from tools.research import rq3_round149_geometry as G


def test_round149_keeps_isotropy_and_relation_weights():
    assert G.ISOTROPY_WEIGHT == 1.0
    assert G.RELATION_LOSS_WEIGHT == 1.0
    assert G.LOG_RATIO_EPS == 1e-6
    assert G.RADIAL_MAX_NORM == 4.0
    assert G.RADIAL_INIT_RADIUS == 1.0
    assert set(G.GROUP_SPECS) == {"A", "B", "C", "D"}
    assert all(bool(spec["fuse_normalize"]) for spec in G.GROUP_SPECS.values())


def test_round149_group_a_is_euclidean_ranking_without_relation_supervision():
    spec = G.GROUP_SPECS["A"]
    assert spec["space"] == "euclidean"
    assert spec["relation_supervision"] is False
    assert spec["fuse_normalize"] is True
    assert G.GROUP_SPECS["B"]["space"] == "hyperbolic"
    assert G.GROUP_SPECS["C"]["space"] == "euclidean"
    assert G.GROUP_SPECS["D"]["space"] == "hyperbolic"
    assert G.GROUP_SPECS["C"]["relation_supervision"] is True
    assert G.GROUP_SPECS["D"]["relation_supervision"] is True


def test_ranking_coordinates_detach_radial_gradient_but_keep_direction_gradient():
    directions = F.normalize(
        torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]], dtype=torch.float64),
        p=2,
        dim=-1,
    ).requires_grad_(True)
    params = torch.tensor(
        [[G.RADIAL_INIT_PARAM + 0.4], [G.RADIAL_INIT_PARAM - 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    valid = torch.tensor([True, True])
    coords = G.ranking_tangent_coordinates(directions, params, valid)
    assert coords.requires_grad
    loss = coords.square().sum()
    loss.backward()
    assert params.grad is None
    assert directions.grad is not None
    assert torch.isfinite(directions.grad).all()
    assert float(directions.grad.abs().sum()) > 0.0


def test_relation_coordinates_propagate_radial_gradient():
    directions = F.normalize(
        torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 2.0]], dtype=torch.float64),
        p=2,
        dim=-1,
    ).detach()
    params = torch.tensor(
        [[G.RADIAL_INIT_PARAM + 0.4], [G.RADIAL_INIT_PARAM - 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    valid = torch.tensor([True, True])
    coords = G.decoupled_tangent_coordinates(directions, params, valid)
    loss = coords.square().sum()
    loss.backward()
    assert params.grad is not None
    assert torch.isfinite(params.grad).all()
    assert float(params.grad.abs().sum()) > 0.0


def test_isotropic_second_moment_loss_zero_for_orthonormal_unit_directions():
    directions = torch.eye(4, dtype=torch.float64)
    loss = G.isotropic_second_moment_loss(directions)
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-12, rtol=0.0)


def test_radial_scale_initialization_and_bounds():
    init_param = torch.tensor([G.RADIAL_INIT_PARAM], dtype=torch.float64)
    scale = G.radial_scale_from_param(init_param)
    assert torch.allclose(scale, torch.ones_like(scale), atol=1e-12, rtol=0.0)
    assert math.isclose(
        G.RADIAL_INIT_PARAM, math.log(1.0 / 3.0), rel_tol=1e-12, abs_tol=1e-12
    )
    extreme = G.radial_scale_from_param(
        torch.tensor([-100.0, 100.0], dtype=torch.float64)
    )
    assert 0.0 < float(extreme[0]) < float(extreme[1]) <= 4.0


def test_decoupled_coordinates_preserve_direction_and_zero_invalid_rows():
    directions = F.normalize(
        torch.tensor([[3.0, 4.0], [-1.0, 2.0], [2.0, -1.0]], dtype=torch.float64),
        p=2,
        dim=-1,
    )
    params = torch.tensor(
        [
            [G.RADIAL_INIT_PARAM - 0.8],
            [G.RADIAL_INIT_PARAM + 0.4],
            [G.RADIAL_INIT_PARAM],
        ],
        dtype=torch.float64,
    )
    valid = torch.tensor([True, True, False])
    coords = G.decoupled_tangent_coordinates(directions, params, valid)
    assert torch.all(coords[2] == 0.0)
    expected = G.radial_scale_from_param(params)
    assert torch.allclose(
        coords.norm(dim=-1, keepdim=True)[:2], expected[:2], atol=1e-12, rtol=0.0
    )
    assert torch.allclose(
        F.normalize(coords[:2], p=2, dim=-1), directions[:2], atol=1e-12, rtol=0.0
    )


def test_round149_keeps_scale_free_relation_order_loss():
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
