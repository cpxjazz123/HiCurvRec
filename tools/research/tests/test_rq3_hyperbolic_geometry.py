"""Tests for the RQ3 Lorentz geometry helpers."""
from __future__ import annotations

import math

import torch

from tools.research.rq3_hyperbolic_geometry import (
    expmap0,
    logmap0,
    lorentz_distance_tangent_matrix,
)


def test_exp_log_are_inverse_for_nonzero_tangent_vectors():
    torch.manual_seed(0)
    value = torch.randn(7, 5, dtype=torch.float64)
    value = value / value.norm(dim=-1, keepdim=True) * torch.linspace(0.1, 1.5, 7)[:, None]
    point = expmap0(value)
    recovered = logmap0(point)
    assert torch.allclose(recovered, value, atol=1e-9, rtol=0.0)
    # Points lie on the curvature -1 hyperboloid: -x0^2 + ||x_space||^2 = -1.
    minkowski = -(point[:, 0] ** 2) + (point[:, 1:] ** 2).sum(dim=-1)
    assert torch.allclose(minkowski, -torch.ones(7, dtype=torch.float64), atol=1e-9)


def test_exp_log_handle_zero_vector():
    value = torch.zeros(2, 4, dtype=torch.float64)
    point = expmap0(value)
    assert torch.allclose(point[:, 0], torch.ones(2, dtype=torch.float64))
    assert torch.allclose(point[:, 1:], torch.zeros(2, 4, dtype=torch.float64))
    assert torch.allclose(logmap0(point), value)


def test_lorentz_distance_zero_on_diagonal_and_symmetric():
    torch.manual_seed(1)
    value = torch.randn(5, 4, dtype=torch.float64)
    distance = lorentz_distance_tangent_matrix(value, value)
    assert torch.allclose(
        torch.diagonal(distance), torch.zeros(5, dtype=distance.dtype), atol=1e-5
    )
    assert torch.allclose(distance, distance.T, atol=1e-5)


def test_lorentz_distance_grows_with_angle_at_fixed_norm():
    left = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    right_near = torch.tensor(
        [[math.cos(0.2), math.sin(0.2), 0.0]], dtype=torch.float64
    )
    right_far = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
    near = float(lorentz_distance_tangent_matrix(left, right_near)[0, 0])
    far = float(lorentz_distance_tangent_matrix(left, right_far)[0, 0])
    assert near > 0.0
    assert far > near


def test_lorentz_distance_grows_with_radial_difference_at_fixed_angle():
    left = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    same_radius = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    larger_radius = torch.tensor([[2.0, 0.0]], dtype=torch.float64)
    zero = float(lorentz_distance_tangent_matrix(left, same_radius)[0, 0])
    radial = float(lorentz_distance_tangent_matrix(left, larger_radius)[0, 0])
    assert abs(zero) < 1e-5
    assert radial > 0.5
