"""Tests for the revised RQ3 norm-controlled hyperbolic geometry helpers."""
from __future__ import annotations

import torch

from tools.research.rq3_revision_geometry import (
    ControlledViewFusion,
    apply_norm_control,
    curvature_distance,
)


def test_unit_norm_control_forces_all_valid_rows_to_unit_norm():
    raw = torch.tensor([[3.0, 4.0], [0.2, -0.1]], dtype=torch.float32)
    controlled = apply_norm_control(raw, fuse_normalize=True, max_norm=4.0)
    norms = controlled.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6, rtol=0.0)


def test_free_norm_control_keeps_varying_radii_and_caps_large_norms():
    norms = torch.tensor([0.2, 1.5, 10.0], dtype=torch.float32)
    raw = torch.zeros(3, 2)
    raw[:, 0] = norms
    controlled = apply_norm_control(raw, fuse_normalize=False, max_norm=4.0)
    out_norms = controlled.norm(dim=-1)
    assert out_norms[0] > 0.1 and out_norms[0] < 0.2
    assert out_norms[1] > 1.4
    assert out_norms[2] < 4.0
    assert torch.all(torch.diff(out_norms) > 0)
    # Direction is retained for the free-norm branch.
    assert torch.allclose(controlled[:, 1], torch.zeros(3), atol=1e-7)


def test_curvature_scales_distances_by_inverse_sqrt_curvature():
    torch.manual_seed(0)
    left = torch.randn(4, 3, dtype=torch.float64)
    right = torch.randn(5, 3, dtype=torch.float64)
    d1 = curvature_distance(left, right, curvature=1.0)
    d4 = curvature_distance(left, right, curvature=4.0)
    assert torch.allclose(d4 * 2.0, d1, atol=1e-10, rtol=0.0)


def test_controlled_fusion_switches_norm_constraint_and_radial_freedom():
    torch.manual_seed(0)
    views = [torch.randn(6, 8) for _ in range(3)]
    valid = [torch.ones(6, dtype=torch.bool) for _ in range(3)]
    constrained = ControlledViewFusion(
        num_views=3, view_dim=8, fusion_dim=8, fuse_normalize=True, max_norm=4.0
    )
    fused, has_any = constrained(views, valid)
    assert torch.all(has_any)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(6), atol=1e-6)
    free = ControlledViewFusion(
        num_views=3, view_dim=8, fusion_dim=8, fuse_normalize=False, max_norm=4.0
    )
    fused_free, _ = free(views, valid)
    free_norms = fused_free.norm(dim=-1)
    assert torch.all(free_norms <= 4.0 + 1e-5)
    assert not torch.allclose(free_norms, torch.ones_like(free_norms), atol=1e-4)
