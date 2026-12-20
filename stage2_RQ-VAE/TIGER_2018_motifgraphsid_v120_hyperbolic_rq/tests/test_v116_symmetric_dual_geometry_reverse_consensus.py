"""TDD contract tests for v116: symmetric unit-budget dual-geometry reverse
consensus combining v41 Euclidean (weight 0.5) and v111 live-view hyperbolic
(weight 0.5) consistency terms on the v3 main objective."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v116_symmetric_dual_geometry_formula_and_stop_gradient():
    torch.manual_seed(1160)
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
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    prototype_logits = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchors, prototype_ids, self_logit=M.NO_SELF_LOGIT
    )
    loss = M.attention_weighted_symmetric_dual_geometry_reverse_consensus_loss(
        fused,
        views,
        attention,
        candidate_weight,
        anchors,
        prototype_ids,
        prototype_logits=prototype_logits,
    )
    with torch.no_grad():
        e_loss = M.attention_weighted_reverse_consensus_euclidean_consistency_loss(
            fused, views, attention, candidate_weight, anchors
        )
        h_loss = (
            M.attention_weighted_live_view_reverse_consensus_lorentz_consistency_loss(
                fused,
                views,
                attention,
                anchors,
                prototype_ids,
                prototype_logits=prototype_logits,
            )
        )
        expected = 0.5 * e_loss + 0.5 * h_loss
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


def test_v116_training_reduces_loss_and_reports_dual_budget_flags():
    rng = np.random.default_rng(1160)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_symmetric_dual_geometry_reverse_consensus_view_fusion(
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
            seed=1160,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.ATTENTION_WEIGHTED_SYMMETRIC_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["symmetric_unit_budget_dual_geometry_reverse_consensus"] is True
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["attention_weighted_live_view_hyperbolic_reverse_consensus"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["reverse_consensus_consistency_branch_weight_sum"] == 1.0
    assert stats["reverse_consensus_euclidean_branch"] is True
    assert stats["reverse_consensus_hyperbolic_branch"] is True
    assert stats["reverse_consensus_euclidean_weight"] == 0.5
    assert stats["reverse_consensus_hyperbolic_weight"] == 0.5
    assert stats["reverse_consensus_euclidean_teacher_views_detached"] is True
    assert stats["reverse_consensus_euclidean_teacher_views_gradient"] is False
    assert stats["reverse_consensus_euclidean_teacher_attention_detached"] is True
    assert stats["reverse_consensus_euclidean_teacher_attention_gradient"] is False
    assert stats["reverse_consensus_euclidean_candidate_table_stop_gradient"] is True
    assert stats["reverse_consensus_euclidean_view_gradient"] is False
    assert stats["reverse_consensus_euclidean_attention_gradient"] is False
    assert stats["reverse_consensus_euclidean_anchor_gradient"] is True
    assert stats["reverse_consensus_euclidean_self_exclusion"] is False
    assert stats["reverse_consensus_hyperbolic_teacher_views_detached"] is False
    assert stats["reverse_consensus_hyperbolic_teacher_views_gradient"] is True
    assert stats["reverse_consensus_hyperbolic_teacher_attention_detached"] is True
    assert stats["reverse_consensus_hyperbolic_teacher_attention_gradient"] is False
    assert stats["reverse_consensus_hyperbolic_teacher_detached"] is False
    assert stats["reverse_consensus_hyperbolic_prototype_stop_gradient"] is True
    assert stats["reverse_consensus_hyperbolic_reused_prototype_logits"] is True
    assert stats["reverse_consensus_hyperbolic_view_gradient"] is True
    assert stats["reverse_consensus_hyperbolic_attention_gradient"] is False
    assert stats["reverse_consensus_hyperbolic_anchor_gradient"] is True
    assert stats["reverse_consensus_hyperbolic_self_exclusion"] is True
    assert stats["reverse_consensus_hyperbolic_symmetric_kl"] is False
    assert stats["protected_v3_main_unchanged"] is True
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


def test_v116_mechanism_identifiers_remain_available_in_v117_tree():
    assert (
        M.ATTENTION_WEIGHTED_SYMMETRIC_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL
        == "lorentz_hyperboloid_view_fusion_attention_weighted_symmetric_dual_geometry_reverse_consensus"
    )
    assert hasattr(
        M,
        "attention_weighted_symmetric_dual_geometry_reverse_consensus_loss",
    )
    assert hasattr(
        M,
        "train_attention_weighted_symmetric_dual_geometry_reverse_consensus_view_fusion",
    )
