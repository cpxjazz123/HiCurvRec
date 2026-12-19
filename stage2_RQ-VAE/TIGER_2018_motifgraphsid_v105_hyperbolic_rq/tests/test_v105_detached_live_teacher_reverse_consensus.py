"""TDD contract tests for v105 equal-budget detached+live attention teacher mixture."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v105_detached_live_teacher_mixture_formula_and_stop_gradient():
    torch.manual_seed(1050)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    views = [
        torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
        for _ in range(3)
    ]
    attention = torch.softmax(torch.randn(n, 3), dim=1).requires_grad_(True)
    candidates = torch.randn(n, M.COORD_DIM, requires_grad=True)
    anchors = torch.tensor([3, 4, 5])

    loss = M.attention_weighted_reverse_consensus_detached_live_teacher_euclidean_loss(
        fused,
        views,
        attention,
        candidates,
        anchors,
    )

    with torch.no_grad():
        probe = candidates.detach()
        view_probs = torch.stack(
            [
                torch.softmax(view_dir.detach()[anchors] @ probe.T, dim=1)
                for view_dir in views
            ],
            dim=1,
        )
    det_w = attention.detach()[anchors].to(dtype=fused.dtype)
    det_w = det_w / det_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    det_teacher = (det_w.unsqueeze(-1) * view_probs).sum(dim=1)
    det_log = torch.log(det_teacher.clamp_min(1e-12))
    live_w = attention[anchors].to(dtype=fused.dtype)
    live_w = live_w / live_w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    live_teacher = (live_w.unsqueeze(-1) * view_probs).sum(dim=1)
    live_log = torch.log(live_teacher.clamp_min(1e-12))
    student_log = torch.log_softmax(fused[anchors] @ probe.T, dim=1)
    expected = 0.5 * (
        det_teacher * (det_log - student_log)
    ).sum(dim=1).mean() + 0.5 * (
        live_teacher * (live_log - student_log)
    ).sum(dim=1).mean()

    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-9, rtol=0.0)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    mask = torch.ones(n, dtype=torch.bool)
    mask[anchors] = False
    assert float(fused.grad[mask].abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert candidates.grad is None or float(candidates.grad.abs().sum()) == 0.0
    assert attention.grad is not None
    assert float(attention.grad[anchors].abs().sum()) > 0.0
    assert float(attention.grad[mask].abs().sum()) == 0.0


def test_v105_training_reduces_loss_and_reports_flags():
    rng = np.random.default_rng(1050)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_detached_live_teacher_reverse_consensus_dual_geometry_view_fusion(
            views,
            valid,
            anchor_ids=anchors,
            target_ids=targets,
            full_catalog_ids=np.arange(n, dtype=np.int64),
            prototype_catalog_ids=np.arange(n, dtype=np.int64),
            epochs=25,
            batch_size=8,
            lr=5e-3,
            weight_decay=0.0,
            seed=1050,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.ATTENTION_WEIGHTED_DETACHED_LIVE_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["reverse_consensus_consistency_space"] == "full_catalog_euclidean_logits"
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "equal_unit_budget_detached_and_live_attention_probability_mixture"
    )
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["attention_weighted_teacher"] is True
    assert stats["detached_teacher_mixture"] is True
    assert stats["live_teacher_mixture"] is True
    assert stats["detached_teacher_mixture_weight"] == 0.5
    assert stats["live_teacher_mixture_weight"] == 0.5
    assert stats["teacher_attention_detached"] is False
    assert stats["live_attention_teacher_gradient"] is True
    assert stats["reverse_consensus_self_exclusion"] is False
    assert stats["consistency_budget_weight"] == 1.0
    assert stats["confidence_weighted_reverse_consensus_consistency"] is False
    assert stats["v3_base_without_attention_reverse_consensus"] is True
    assert stats["cross_geometry_consistency"] is False
    assert stats["self_exclusion_euclidean"] is False
    assert stats["self_exclusion_prototype"] is True
    assert stats["prototype_weight"] == 1.0
    assert stats["catalog"] == n
    assert stats["prototype_catalog"] == n
    assert stats["events"] == 8
    assert candidates.weight.shape == (n, M.FUSION_DIM)
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)


def test_v105_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v105_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_attention_weighted_detached_live_teacher_reverse_consensus_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
