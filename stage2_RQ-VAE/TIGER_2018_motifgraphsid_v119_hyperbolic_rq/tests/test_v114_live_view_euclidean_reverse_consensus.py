"""TDD contract tests for v114: attention-weighted Euclidean reverse
consensus with LIVE per-view teacher views, detached attention weights, and
detached candidate-table probe on the v41/v3 dual-geometry base."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v114_live_view_euclidean_formula_and_stop_gradient():
    torch.manual_seed(1140)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    views = [
        torch.nn.functional.normalize(
            torch.randn(n, M.COORD_DIM), dim=-1
        ).requires_grad_(True)
        for _ in range(3)
    ]
    attention = torch.softmax(torch.randn(n, 3), dim=1).requires_grad_(True)
    candidate_weight = torch.randn(n + 4, M.COORD_DIM).requires_grad_(True)
    anchors = torch.tensor([3, 4, 5])
    loss = M.attention_weighted_live_view_reverse_consensus_euclidean_consistency_loss(
        fused,
        views,
        attention,
        candidate_weight,
        anchors,
    )
    with torch.no_grad():
        probe_weight = candidate_weight.detach()
        weights = attention.detach()[anchors].to(dtype=fused.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        view_probs = torch.stack(
            [
                torch.softmax(view_dir[anchors] @ probe_weight.T, dim=1)
                for view_dir in views
            ],
            dim=1,
        )
        teacher = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        student_logits = fused[anchors] @ probe_weight.T
        expected = (
            teacher
            * (
                torch.log(teacher.clamp_min(1e-12))
                - torch.log_softmax(student_logits, dim=1)
            )
        ).sum(dim=1).mean()
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-9, rtol=0.0)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is not None
        assert float(view_dir.grad[anchors].abs().sum()) > 0.0
        assert float(view_dir.grad[non_anchor_mask].abs().sum()) == 0.0
    assert attention.grad is None or float(attention.grad.abs().sum()) == 0.0
    assert (
        candidate_weight.grad is None
        or float(candidate_weight.grad.abs().sum()) == 0.0
    )


def test_v114_training_reduces_loss_and_reports_live_view_flags():
    rng = np.random.default_rng(1140)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_live_view_reverse_consensus_dual_geometry_view_fusion(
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
            seed=1140,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert (
        stats["attention_weighted_live_view_reverse_consensus_consistency_dual_geometry"]
        is True
    )
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["reverse_consensus_consistency_space"] == "full_catalog_euclidean_logits"
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "attention_weighted_probability_mean_live_views"
    )
    assert stats["reverse_consensus_euclidean_branch"] is True
    assert stats["reverse_consensus_euclidean_weight"] == 1.0
    assert stats["reverse_consensus_hyperbolic_branch"] is False
    assert stats["reverse_consensus_euclidean_teacher_views_detached"] is False
    assert stats["reverse_consensus_euclidean_teacher_views_gradient"] is True
    assert stats["reverse_consensus_euclidean_teacher_attention_detached"] is True
    assert stats["reverse_consensus_euclidean_teacher_attention_gradient"] is False
    assert stats["reverse_consensus_euclidean_candidate_table_stop_gradient"] is True
    assert stats["reverse_consensus_euclidean_view_gradient"] is True
    assert stats["reverse_consensus_euclidean_anchor_gradient"] is True
    assert stats["reverse_consensus_euclidean_attention_gradient"] is False
    assert stats["reverse_consensus_euclidean_self_exclusion"] is False
    assert stats["protected_v3_main_unchanged"] is True
    assert stats["self_exclusion_euclidean"] is False
    assert stats["self_exclusion_prototype"] is True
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


def test_v114_mechanism_identifiers_remain_available_in_v115_tree():
    assert (
        M.ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
        == "lorentz_hyperboloid_view_fusion_attention_weighted_live_view_reverse_consensus_consistency_dual_geometry"
    )
    assert hasattr(
        M,
        "attention_weighted_live_view_reverse_consensus_euclidean_consistency_loss",
    )
    assert hasattr(
        M,
        "train_attention_weighted_live_view_reverse_consensus_dual_geometry_view_fusion",
    )
