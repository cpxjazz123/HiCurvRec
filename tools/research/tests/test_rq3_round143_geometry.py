"""TDD contract tests for round-143 isotropic second-moment geometry mechanism."""
from __future__ import annotations

import torch

from tools.research import rq3_round143_geometry as G


def test_isotropic_second_moment_loss_zero_for_orthonormal_frame():
    coords = torch.eye(4, dtype=torch.float64)
    loss = G.isotropic_second_moment_loss(coords)
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-12, rtol=0.0)


def test_isotropic_second_moment_loss_collapsed_value_and_rotation_invariance():
    collapsed = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]] * 4, dtype=torch.float64
    )
    loss = G.isotropic_second_moment_loss(collapsed)
    expected = torch.tensor(3.0, dtype=torch.float64)
    assert torch.allclose(loss, expected, atol=1e-12, rtol=0.0)
    torch.manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn(4, 4, dtype=torch.float64))
    rotated = G.isotropic_second_moment_loss(collapsed @ q)
    assert torch.allclose(rotated, loss, atol=1e-10, rtol=0.0)


def test_round143_config_enables_fixed_unit_weight_isotropy():
    assert G.ISOTROPY_WEIGHT == 1.0
    assert set(G.GROUP_SPECS) == {"A", "B", "C", "D"}
