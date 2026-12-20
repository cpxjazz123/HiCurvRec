"""TDD contract tests for v120: uniform-view probability-mean hyperbolic
reverse consensus with live per-view teacher directions, uniform weights over
available views, detached fused prototypes, and the v3 main objective unchanged."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v120_uniform_probability_mean_formula_and_stop_gradient():
    torch.manual_seed(1200)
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
    raw_attention = torch.zeros(n, 3)
    raw_attention[:, 0] = 0.7
    raw_attention[:, 1] = 0.3
    raw_attention[4, 0] = 1.0
    raw_attention[4, 1] = 0.0
    attention = raw_attention.clone().requires_grad_(True)
    anchors = torch.tensor([3, 4, 5])
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    prototype_logits = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchors, prototype_ids, self_logit=M.NO_SELF_LOGIT
    )
    loss = M.live_view_uniform_probability_mean_reverse_consensus_lorentz_consistency_loss(
        fused,
        views,
        attention,
        anchors,
        prototype_ids,
        prototype_logits=prototype_logits,
    )
    with torch.no_grad():
        self_mask = prototype_ids.unsqueeze(0) == anchors.unsqueeze(1)
        available = attention.detach() > 0
        weights = available[anchors].to(dtype=fused.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        prototypes = fused.detach()[prototype_ids]
        view_probs = []
        for view_dir in views:
            view_anchor = view_dir[anchors].to(dtype=fused.dtype)
            view_logits = -M.hyperbolic_distance_tangent_matrix(
                view_anchor, prototypes
            )
            view_logits = view_logits.masked_fill(
                self_mask, float(M.NO_SELF_LOGIT)
            )
            view_probs.append(torch.softmax(view_logits, dim=1))
        teacher = (
            weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)
        ).sum(dim=1)
        student_logits = -M.hyperbolic_distance_tangent_matrix(
            fused[anchors], prototypes
        )
        student_logits = student_logits.masked_fill(
            self_mask, float(M.NO_SELF_LOGIT)
        )
        expected = (
            teacher
            * (
                torch.log(teacher.clamp_min(1e-12))
                - torch.log_softmax(student_logits, dim=1)
            )
        ).sum(dim=1).mean()
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-9, rtol=0.0)
    recomputed = M.live_view_uniform_probability_mean_reverse_consensus_lorentz_consistency_loss(
        fused,
        views,
        attention,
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
    proto_only = torch.tensor([0, 1, 2, 6])
    assert float(fused.grad[proto_only].abs().sum()) == 0.0
    assert views[0].grad is not None
    assert float(views[0].grad[anchors].abs().sum()) > 0.0
    assert float(views[0].grad[non_anchor_mask].abs().sum()) == 0.0
    assert views[1].grad is not None
    assert float(views[1].grad[anchors].abs().sum()) > 0.0
    assert float(views[1].grad[non_anchor_mask].abs().sum()) == 0.0
    assert views[2].grad is None or float(views[2].grad.abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is None or float(view_dir.grad[non_anchor_mask].abs().sum()) == 0.0
    assert attention.grad is None or float(attention.grad.abs().sum()) == 0.0


def test_v120_training_reduces_loss_and_reports_uniform_view_flags():
    rng = np.random.default_rng(1200)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_live_view_uniform_probability_mean_hyperbolic_reverse_consensus_dual_geometry_view_fusion(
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
            seed=1200,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.LIVE_VIEW_UNIFORM_PROBABILITY_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["live_view_uniform_probability_mean_hyperbolic_reverse_consensus"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["reverse_consensus_consistency_space"] == "valid_catalog_hyperbolic_prototype_logits"
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "uniform_probability_mean_available_live_views"
    )
    assert stats["reverse_consensus_consistency_support"] == "valid_self_excluded_prototype_catalog"
    assert stats["reverse_consensus_euclidean_branch"] is False
    assert stats["reverse_consensus_hyperbolic_branch"] is True
    assert stats["reverse_consensus_hyperbolic_weight"] == 1.0
    assert stats["reverse_consensus_hyperbolic_uniform_probability_mean"] is True
    assert stats["reverse_consensus_hyperbolic_logit_consensus"] is False
    assert stats["reverse_consensus_hyperbolic_per_view_kl"] is False
    assert stats["reverse_consensus_hyperbolic_live_prototype"] is False
    assert stats["reverse_consensus_hyperbolic_symmetric_kl"] is False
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
    assert stats["reverse_consensus_hyperbolic_prototype_gradient"] is False
    assert stats["reverse_consensus_hyperbolic_self_exclusion"] is True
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


def test_v120_mechanism_identifiers_remain_available_in_v121_tree():
    assert (
        M.LIVE_VIEW_UNIFORM_PROBABILITY_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
        == "lorentz_hyperboloid_view_fusion_live_view_uniform_probability_mean_hyperbolic_reverse_consensus_dual_geometry"
    )
    assert hasattr(
        M,
        "live_view_uniform_probability_mean_reverse_consensus_lorentz_consistency_loss",
    )
    assert hasattr(
        M,
        "train_live_view_uniform_probability_mean_hyperbolic_reverse_consensus_dual_geometry_view_fusion",
    )
