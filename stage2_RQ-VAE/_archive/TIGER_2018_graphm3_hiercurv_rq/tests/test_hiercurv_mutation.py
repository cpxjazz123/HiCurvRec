"""Issue #522: mutations A-D must each be caught."""
from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import ricci as RC  # noqa: E402


def test_mutation_a_ignoring_the_valid_mask_changes_the_anchor():
    torch.manual_seed(31)
    field = RC.HierCurvField()
    field.alpha0.data.fill_(0.3)
    z = torch.zeros(6, RC.DIM)
    kappa = torch.linspace(-0.2, 0.2, 6)
    valid = torch.tensor([True, True, True, True, False, False])
    masked = RC.ricci_loss(field, z, kappa, valid, weight=1.0)
    unmasked = RC.ricci_loss(field, z, kappa, torch.ones(6, dtype=torch.bool), weight=1.0)
    assert not torch.allclose(masked, unmasked)


def test_mutation_b_group_curvature_changes_the_layer_output():
    torch.manual_seed(37)
    layer = RC.HierGyroLinear(16, 16)
    z12 = torch.randn(3, 16)
    q3 = torch.randn(3, 16)
    per_part = torch.tensor([[0.4, -0.4, 0.25, -0.25]]).repeat(3, 1)
    grouped = per_part.mean(dim=-1, keepdim=True).repeat(1, 4)
    assert not torch.allclose(
        layer(z12, q3, per_part, torch.zeros(4), cold_curvature=False),
        layer(z12, q3, grouped, torch.zeros(4), cold_curvature=False))


def test_mutation_c_detaching_errors_are_visible():
    torch.manual_seed(41)
    field = RC.HierCurvField()
    field.w_kappa.data.normal_()
    z = torch.randn(5, RC.DIM, requires_grad=True)
    kappa = torch.zeros(5)
    valid = torch.ones(5, dtype=torch.bool)
    RC.ricci_loss(field, z, kappa, valid, weight=1.0).backward()
    assert z.grad is None
    # The mutated variant (no detach inside) would produce a gradient.
    c12 = field.prefix_curvatures(z)
    c12.mean().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0


def test_mutation_d_sharing_the_prefix_curvature_for_l3_changes_output():
    torch.manual_seed(43)
    layer = RC.HierGyroLinear(16, 16)
    z12 = torch.randn(4, 16)
    q3 = torch.randn(4, 16)
    c12 = torch.full((4, 4), 0.2)
    c3 = torch.full((4,), -0.3)
    decoupled = layer(z12, q3, c12, c3, cold_curvature=False)
    shared = layer(z12, q3, c12, c12[0], cold_curvature=False)
    assert not torch.allclose(decoupled, shared)
