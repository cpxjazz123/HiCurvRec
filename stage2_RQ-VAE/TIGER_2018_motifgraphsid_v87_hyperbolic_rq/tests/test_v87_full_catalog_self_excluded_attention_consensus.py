"""TDD contract tests for v87 full-catalog self-excluded attention reverse consensus."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v87_self_excluded_full_catalog_attention_consensus_loss_exact_and_stop_gradient():
    torch.manual_seed(87)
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

    loss = M.self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
        fused, views, attention, candidates, anchors
    )

    with torch.no_grad():
        anchor_live = fused[anchors]
        probe = candidates.detach()
        weights = attention.detach()[anchors]
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        rows = torch.arange(anchors.shape[0])
        view_probs = []
        for view_dir in views:
            view_logits = view_dir.detach()[anchors] @ probe.T
            view_logits[rows, anchors] = float("-inf")
            view_probs.append(torch.softmax(view_logits, dim=1))
        view_probs = torch.stack(view_probs, dim=1)
        teacher = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        teacher_log = torch.log(teacher.clamp_min(1e-12))
        student_logits = anchor_live @ probe.T
        student_logits[rows, anchors] = float("-inf")
        student_log_probs = torch.log_softmax(student_logits, dim=1)
        kl_terms = teacher * (teacher_log - student_log_probs)
        kl_terms[rows, anchors] = 0.0
        expected = kl_terms.sum(dim=1).mean()
        assert float(teacher[rows, anchors].abs().sum()) == 0.0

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


def test_v87_self_excluded_full_catalog_attention_consensus_training_reduces_loss():
    rng = np.random.default_rng(870)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_self_excluded_full_catalog_attention_reverse_consensus_dual_geometry_view_fusion(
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
            seed=870,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.SELF_EXCLUDED_FULL_CATALOG_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert (
        stats["reverse_consensus_consistency_space"]
        == "full_catalog_euclidean_logits_self_excluded"
    )
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "attention_weighted_probability_mean"
    )
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["self_excluded_full_catalog_attention_reverse_consensus"] is True
    assert stats["full_catalog_reverse_consensus_self_exclusion"] is True
    assert stats["confidence_weighted_reverse_consensus_consistency"] is False
    assert stats["cross_geometry_consistency"] is False
    assert stats["cross_geometry_consistency_weight"] == 0.0
    assert stats["v3_base_without_attention_reverse_consensus"] is False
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


def test_v87_self_excluded_mask_uses_catalog_column_mapping():
    torch.manual_seed(871)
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
    loss = M.self_excluded_full_catalog_attention_reverse_consensus_euclidean_consistency_loss(
        fused,
        views,
        attention,
        candidates,
        anchors,
        anchor_catalog_ids=anchor_columns,
    )
    with torch.no_grad():
        probe = candidates.detach()
        weights = attention.detach()[anchors]
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        rows = torch.arange(anchors.shape[0])
        view_probs = []
        for view_dir in views:
            logits = view_dir.detach()[anchors] @ probe.T
            logits[rows, anchor_columns] = float("-inf")
            view_probs.append(torch.softmax(logits, dim=1))
        teacher = (weights.unsqueeze(-1) * torch.stack(view_probs, dim=1)).sum(dim=1)
        teacher_log = torch.log(teacher.clamp_min(1e-12))
        student_logits = fused[anchors] @ probe.T
        student_logits[rows, anchor_columns] = float("-inf")
        kl_terms = teacher * (
            teacher_log - torch.log_softmax(student_logits, dim=1)
        )
        kl_terms[rows, anchor_columns] = 0.0
        expected = kl_terms.sum(dim=1).mean()
    assert torch.allclose(loss, expected, atol=1e-10, rtol=0.0)


def test_v87_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v87_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_self_excluded_full_catalog_attention_reverse_consensus_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
