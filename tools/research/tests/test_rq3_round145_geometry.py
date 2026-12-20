"""TDD contract tests for round-145 radial-free bounded tangent targets."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tools.research import rq3_round145_geometry as G


def test_round145_disables_global_isotropy_and_uses_radial_free_groups():
    assert G.ISOTROPY_WEIGHT == 0.0
    assert G.RELATION_LOSS_WEIGHT == 1.0
    assert G.LOG_RATIO_EPS == 1e-6
    assert G.RADIAL_MAX_NORM == 4.0
    assert set(G.GROUP_SPECS) == {"A", "B", "C", "D"}
    assert all(not bool(spec["fuse_normalize"]) for spec in G.GROUP_SPECS.values())


def test_bounded_radial_control_varies_norm_and_respects_fixed_cap():
    raw = torch.tensor([[3.0, 0.0], [0.1, 0.0]], dtype=torch.float64)
    controlled = G.apply_norm_control(
        raw, fuse_normalize=False, max_norm=G.RADIAL_MAX_NORM
    )
    norms = controlled.norm(dim=-1)
    assert 0.0 < float(norms[1]) < float(norms[0]) < G.RADIAL_MAX_NORM
    raw_norms = raw.norm(dim=-1)
    expected = G.RADIAL_MAX_NORM * torch.tanh(raw_norms / G.RADIAL_MAX_NORM)
    assert torch.allclose(norms, expected, atol=1e-12, rtol=0.0)


def test_radial_control_preserves_direction_and_removes_unit_norm_freeze():
    raw = torch.tensor([[1.2, 0.9], [-0.4, 2.0]], dtype=torch.float64)
    controlled = G.apply_norm_control(
        raw, fuse_normalize=False, max_norm=G.RADIAL_MAX_NORM
    )
    assert torch.allclose(
        F.normalize(controlled, p=2, dim=-1),
        F.normalize(raw, p=2, dim=-1),
        atol=1e-12,
        rtol=0.0,
    )
    unit = G.apply_norm_control(
        raw, fuse_normalize=True, max_norm=G.RADIAL_MAX_NORM
    )
    assert torch.allclose(unit.norm(dim=-1), torch.ones(2, dtype=torch.float64))
    assert not torch.allclose(
        controlled.norm(dim=-1), torch.ones(2, dtype=torch.float64)
    )


def test_round145_keeps_scale_free_relation_order_loss():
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
