"""TDD contract tests for v89 hyperbolic prototype-space attention reverse consensus."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v89_hyperbolic_prototype_space_attention_consensus_loss_exact_and_stop_gradient():
    torch.manual_seed(890)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    views = [
        torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
        for _ in range(3)
    ]
    attention = torch.softmax(torch.randn(n, 3), dim=1).requires_grad_(True)
    anchors = torch.tensor([3, 4, 5])
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])

    loss = M.hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss(
        fused, views, attention, anchors, prototype_ids
    )

    with torch.no_grad():
        prototypes = fused.detach()[prototype_ids]
        weights = attention.detach()[anchors]
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        self_mask = prototype_ids.unsqueeze(0) == anchors.unsqueeze(1)
        view_probs = []
        for view_dir in views:
            logits = -M.hyperbolic_distance_tangent_matrix(
                view_dir.detach()[anchors], prototypes
            )
            logits = logits.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
            view_probs.append(torch.softmax(logits, dim=1))
        teacher = (weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)).sum(dim=1)
        teacher_log = torch.log(teacher.clamp_min(1e-12))
        assert float(teacher[0, 3]) < 1e-12
        assert float(teacher[1, 4]) < 1e-12
        assert float(teacher[2, 5]) < 1e-12
        student_logits = -M.hyperbolic_distance_tangent_matrix(
            fused[anchors], prototypes
        )
        student_logits = student_logits.masked_fill(
            self_mask, float(M.NO_SELF_LOGIT)
        )
        student_log_probs = torch.log_softmax(student_logits, dim=1)
        expected = (teacher * (teacher_log - student_log_probs)).sum(dim=1).mean()

    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-10, rtol=0.0)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert attention.grad is None or float(attention.grad.abs().sum()) == 0.0


def test_v89_hyperbolic_prototype_space_attention_consensus_training_reduces_loss():
    rng = np.random.default_rng(890)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_hyperbolic_prototype_space_attention_reverse_consensus_dual_geometry_view_fusion(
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
            seed=890,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.HYPERBOLIC_PROTOTYPE_SPACE_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert (
        stats["reverse_consensus_consistency_space"]
        == "prototype_catalog_lorentz_hyperbolic_logits"
    )
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "attention_weighted_probability_mean"
    )
    assert stats["hyperbolic_prototype_space_attention_reverse_consensus_consistency"] is True
    assert stats["hyperbolic_prototype_space_consistency_curvature"] == 1.0
    assert stats["hyperbolic_prototype_space_consistency_self_exclusion"] is True
    assert stats["hyperbolic_prototype_space_consistency_prototype_catalog"] == 20
    assert stats["euclidean_full_catalog_attention_reverse_consensus"] is False
    assert stats["self_excluded_full_catalog_attention_reverse_consensus"] is False
    assert stats["confidence_weighted_reverse_consensus_consistency"] is False
    assert stats["cross_geometry_consistency"] is False
    assert stats["cross_geometry_consistency_weight"] == 0.0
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


def test_v89_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v89_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_hyperbolic_prototype_space_attention_reverse_consensus_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
