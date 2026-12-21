"""TDD contract tests for v92 equal three-way attention consensus mixture."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v92_three_way_mixture_loss_exact_weights_and_stop_gradient():
    torch.manual_seed(920)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(n, M.COORD_DIM))
    views = [
        torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
        for _ in range(3)
    ]
    attention = torch.softmax(torch.randn(n, 3), dim=1).requires_grad_(True)
    anchors = torch.tensor([3, 4, 5])
    anchor_columns = torch.tensor([8, 0, 2])
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])

    loss = M.three_way_attention_reverse_consensus_mixture_loss(
        fused, views, attention, candidates, anchors, anchor_columns, prototype_ids
    )

    with torch.no_grad():
        euclid_full = M.attention_weighted_reverse_consensus_euclidean_consistency_loss(
            fused.detach(),
            [v.detach() for v in views],
            attention.detach(),
            candidates.detach(),
            anchors,
        )
        euclid_self = M.self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
            fused.detach(),
            [v.detach() for v in views],
            attention.detach(),
            candidates.detach(),
            anchors,
            anchor_columns,
        )
        hyper = M.hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
            fused.detach(),
            [v.detach() for v in views],
            attention.detach(),
            anchors,
            prototype_ids,
        )
        expected = (euclid_full + euclid_self + hyper) / 3.0

    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-10, rtol=0.0)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
    assert candidates.grad is None or float(candidates.grad.abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert attention.grad is None or float(attention.grad.abs().sum()) == 0.0


def test_v92_three_way_mixture_training_reduces_loss():
    rng = np.random.default_rng(920)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_three_way_attention_reverse_consensus_mixture_dual_geometry_view_fusion(
            views,
            valid,
            anchor_ids=anchors,
            target_ids=targets,
            full_catalog_ids=np.arange(n, dtype=np.int64),
            prototype_catalog_ids=np.arange(20, dtype=np.int64),
            epochs=25,
            batch_size=8,
            lr=5e-3,
            weight_decay=0.0,
            seed=920,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.THREE_WAY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["three_way_attention_reverse_consensus_mixture"] is True
    assert stats["consistency_budget_weight"] == 1.0
    assert abs(stats["euclidean_full_catalog_attention_reverse_consensus_weight"] - 1.0 / 3.0) < 1e-12
    assert abs(stats["self_excluded_euclidean_full_catalog_attention_reverse_consensus_weight"] - 1.0 / 3.0) < 1e-12
    assert abs(stats["hyperbolic_prototype_space_attention_reverse_consensus_weight"] - 1.0 / 3.0) < 1e-12
    assert stats["euclidean_full_catalog_attention_reverse_consensus"] is True
    assert stats["self_excluded_full_catalog_attention_reverse_consensus"] is True
    assert stats["full_catalog_reverse_consensus_self_exclusion"] is True
    assert stats["hyperbolic_prototype_space_attention_reverse_consensus_consistency"] is True
    assert stats["hyperbolic_prototype_space_consistency_curvature"] == 1.0
    assert stats["hyperbolic_prototype_space_consistency_self_exclusion"] is True
    assert stats["hyperbolic_prototype_space_consistency_prototype_catalog"] == 20
    assert stats["confidence_weighted_reverse_consensus_consistency"] is False
    assert stats["cross_geometry_consistency"] is False
    assert stats["cross_geometry_consistency_weight"] == 0.0
    assert stats["v3_base_without_attention_reverse_consensus"] is False
    assert stats["self_exclusion_euclidean"] is False
    assert stats["self_exclusion_prototype"] is True
    assert stats["prototype_weight"] == 1.0
    assert stats["catalog"] == n
    assert stats["prototype_catalog"] == 20
    assert stats["events"] == 8
    assert candidates.weight.shape == (n, M.FUSION_DIM)
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)


def test_v92_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v92_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_full_and_self_excluded_euclidean_and_hyperbolic_prototype_attention_reverse_consensus_three_way_unit_budget_mixture_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
