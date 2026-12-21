"""TDD contract tests for v110: v41 attention-weighted Euclidean reverse
consensus preserved plus an attention-weighted logit-space Lorentz prototype
consensus teacher matched to the live fused-anchor Lorentz student."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v110_dual_geometry_logit_consensus_formula_and_stop_gradient():
    torch.manual_seed(1100)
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
    candidate_weight = torch.randn(n, M.COORD_DIM).requires_grad_(True)
    anchors = torch.tensor([3, 4, 5])
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    prototype_logits = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchors, prototype_ids, self_logit=M.NO_SELF_LOGIT
    )
    loss = M.attention_weighted_dual_geometry_logit_consensus_loss(
        fused,
        views,
        attention,
        candidate_weight,
        anchors,
        prototype_ids,
        prototype_logits=prototype_logits,
    )
    with torch.no_grad():
        euclid = M.attention_weighted_reverse_consensus_euclidean_consistency_loss(
            fused.detach(),
            [v.detach() for v in views],
            attention.detach(),
            candidate_weight.detach(),
            anchors,
        )
        self_mask = prototype_ids.unsqueeze(0) == anchors.unsqueeze(1)
        weights = attention.detach()[anchors].to(dtype=fused.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        prototypes = fused.detach()[prototype_ids]
        consensus_logits = torch.zeros(
            (anchors.numel(), prototype_ids.numel()), dtype=fused.dtype
        )
        for index, view_dir in enumerate(views):
            view_anchor = view_dir.detach()[anchors].to(dtype=fused.dtype)
            view_logits = -M.hyperbolic_distance_tangent_matrix(
                view_anchor, prototypes
            )
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        consensus_logits = consensus_logits.masked_fill(
            self_mask, float(M.NO_SELF_LOGIT)
        )
        teacher = torch.softmax(consensus_logits, dim=1)
        student_logits = -M.hyperbolic_distance_tangent_matrix(
            fused[anchors], prototypes
        )
        student_logits = student_logits.masked_fill(
            self_mask, float(M.NO_SELF_LOGIT)
        )
        hyper = (
            teacher
            * (
                torch.log(teacher.clamp_min(1e-12))
                - torch.log_softmax(student_logits, dim=1)
            )
        ).sum(dim=1).mean()
        expected = euclid + hyper
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-9, rtol=0.0)
    recomputed = M.attention_weighted_dual_geometry_logit_consensus_loss(
        fused,
        views,
        attention,
        candidate_weight,
        anchors,
        prototype_ids,
        prototype_logits=None,
    )
    assert torch.allclose(loss, recomputed, atol=1e-9, rtol=0.0)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert attention.grad is None or float(attention.grad.abs().sum()) == 0.0
    assert candidate_weight.grad is None or float(candidate_weight.grad.abs().sum()) == 0.0


def test_v110_training_reduces_loss_and_reports_logit_consensus_flags():
    rng = np.random.default_rng(1100)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_dual_geometry_logit_consensus_view_fusion(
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
            seed=1100,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.ATTENTION_WEIGHTED_DUAL_GEOMETRY_LOGIT_CONSENSUS_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["attention_weighted_dual_geometry_logit_consensus"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert (
        stats["reverse_consensus_consistency_space"]
        == "dual_geometry_full_catalog_euclidean_and_logit_consensus_hyperbolic_prototype_logits"
    )
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "attention_weighted_probability_mean_and_logit_consensus"
    )
    assert stats["reverse_consensus_euclidean_branch"] is True
    assert stats["reverse_consensus_hyperbolic_branch"] is True
    assert stats["reverse_consensus_euclidean_weight"] == 1.0
    assert stats["reverse_consensus_hyperbolic_weight"] == 1.0
    assert (
        stats["reverse_consensus_euclidean_teacher_aggregation"]
        == "attention_weighted_probability_mean"
    )
    assert (
        stats["reverse_consensus_hyperbolic_teacher_aggregation"]
        == "attention_weighted_logit_consensus"
    )
    assert stats["reverse_consensus_hyperbolic_logit_consensus"] is True
    assert stats["reverse_consensus_hyperbolic_probability_mean"] is False
    assert stats["reverse_consensus_euclidean_teacher_attention_detached"] is True
    assert stats["reverse_consensus_euclidean_teacher_detached"] is True
    assert stats["reverse_consensus_euclidean_candidate_table_detached"] is True
    assert stats["reverse_consensus_euclidean_view_gradient"] is False
    assert stats["reverse_consensus_euclidean_attention_gradient"] is False
    assert stats["reverse_consensus_euclidean_anchor_gradient"] is True
    assert stats["reverse_consensus_euclidean_self_exclusion"] is False
    assert stats["reverse_consensus_hyperbolic_teacher_attention_detached"] is True
    assert stats["reverse_consensus_hyperbolic_teacher_detached"] is True
    assert stats["reverse_consensus_hyperbolic_prototype_stop_gradient"] is True
    assert stats["reverse_consensus_hyperbolic_reused_prototype_logits"] is True
    assert stats["reverse_consensus_hyperbolic_view_gradient"] is False
    assert stats["reverse_consensus_hyperbolic_attention_gradient"] is False
    assert stats["reverse_consensus_hyperbolic_anchor_gradient"] is True
    assert stats["reverse_consensus_hyperbolic_self_exclusion"] is True
    assert stats["v41_euclidean_reverse_consensus_preserved"] is True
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


def test_v110_mechanism_identifiers_remain_available_in_v111_tree():
    assert (
        M.ATTENTION_WEIGHTED_DUAL_GEOMETRY_LOGIT_CONSENSUS_MODEL
        == "lorentz_hyperboloid_view_fusion_attention_weighted_dual_geometry_logit_consensus"
    )
    assert hasattr(M, "attention_weighted_dual_geometry_logit_consensus_loss")
    assert hasattr(
        M,
        "train_attention_weighted_dual_geometry_logit_consensus_view_fusion",
    )
