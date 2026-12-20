"""Tests for the decoupled bounded-radius Euclidean/hyperbolic model."""
from __future__ import annotations

import torch

from tools.research.rq3_revision2_radial import (
    R_MAX,
    R_MIN,
    BoundedRadial,
    RadialGeometryModel,
)


def test_bounded_radial_initializes_midpoint_and_stays_in_range():
    head = BoundedRadial(4)
    out = head(torch.randn(7, 4))
    mid = 0.5 * (R_MIN + R_MAX)
    assert torch.allclose(out, torch.full((7, 1), mid), atol=1e-6)
    with torch.no_grad():
        head.weight.fill_(3.0)
        head.bias.fill_(0.0)
    out = head(torch.ones(5, 4))
    assert torch.all(out > R_MIN) and torch.all(out < R_MAX)
    out2 = head(torch.zeros(5, 4))
    assert torch.allclose(out2, torch.full((5, 1), 0.5 * (R_MIN + R_MAX)), atol=1e-6)


def test_geometry_models_share_parameter_count_and_radius_bounds():
    torch.manual_seed(0)
    views = [torch.randn(6, 8) for _ in range(3)]
    valid = [torch.ones(6, dtype=torch.bool) for _ in range(3)]
    eu = RadialGeometryModel(
        num_items=20, num_views=3, view_dim=8, fusion_dim=8, geometry="euclidean"
    )
    hy = RadialGeometryModel(
        num_items=20, num_views=3, view_dim=8, fusion_dim=8, geometry="hyperbolic"
    )
    eu_params = sum(p.numel() for p in eu.parameters())
    hy_params = sum(p.numel() for p in hy.parameters())
    assert eu_params == hy_params
    for model in (eu, hy):
        coords, is_valid = model.item_coords(views, valid)
        assert torch.equal(is_valid, valid[0])
        norms = coords.norm(dim=-1)
        assert torch.all(norms[valid[0]] >= R_MIN - 1e-5)
        assert torch.all(norms[valid[0]] <= R_MAX + 1e-5)
        candidate_coords = model.candidate_coords()
        assert candidate_coords.shape == (20, 8)
        cnorm = candidate_coords.norm(dim=-1)
        assert torch.all(cnorm >= R_MIN - 1e-5) and torch.all(cnorm <= R_MAX + 1e-5)
        logits = model.logits(coords, candidate_coords, torch.tensor([0, 1, 2]),
                              torch.arange(20))
        assert logits.shape == (3, 20)
        assert torch.isfinite(logits).all()
        assert torch.all(logits[0, 0] < -1e8)
