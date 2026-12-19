"""TDD contract tests for v96 attention-weighted Lorentz logit-consensus to Euclidean consistency."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v96_logit_consensus_lorentz_to_euclid_formula_and_stop_gradient():
    torch.manual_seed(960)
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
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    prototype_rows = torch.tensor([0, 1, 2, 3, 4, 5, 6])

    loss = M.attention_weighted_logit_consensus_prototype_support_lorentz_to_euclidean_consistency_loss(
        fused,
        views,
        attention,
        candidates,
        anchors,
        prototype_ids,
        prototype_rows,
    )

    with torch.no_grad():
        mask = prototype_ids.unsqueeze(0) == anchors.unsqueeze(1)
        weights = attention.detach()[anchors].to(dtype=fused.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        prototypes = fused.detach()[prototype_ids]
        consensus_logits = torch.zeros(
            (anchors.numel(), prototype_ids.numel()), dtype=fused.dtype
        )
        for index, view_dir in enumerate(views):
            view_anchor = view_dir.detach()[anchors].to(dtype=fused.dtype)
            view_logits = -M.hyperbolic_distance_tangent_matrix(view_anchor, prototypes)
            consensus_logits = (
                consensus_logits + weights[:, index].unsqueeze(1) * view_logits
            )
        consensus_logits = consensus_logits.masked_fill(mask, float(M.NO_SELF_LOGIT))
        teacher = torch.softmax(consensus_logits, dim=1)
        probe = candidates.detach()[prototype_rows]
        student_logits = fused[anchors] @ probe.T
        student_logits = student_logits.masked_fill(mask, float(M.NO_SELF_LOGIT))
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
    assert candidates.grad is None or float(candidates.grad.abs().sum()) == 0.0
    for view_dir in views:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert attention.grad is None or float(attention.grad.abs().sum()) == 0.0


def test_v96_training_reduces_loss_and_reports_flags():
    rng = np.random.default_rng(960)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_logit_consensus_prototype_support_lorentz_to_euclidean_consistency_dual_geometry_view_fusion(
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
            seed=960,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.ATTENTION_WEIGHTED_LOGIT_CONSENSUS_PROTOTYPE_SUPPORT_LORENTZ_TO_EUCLIDEAN_CONSISTENCY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is False
    assert stats["reverse_consensus_consistency_weight"] == 0.0
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["attention_weighted_teacher"] is True
    assert stats["logit_consensus_teacher"] is True
    assert stats["reverse_consensus_self_exclusion"] is True
    assert stats["cross_geometry_support"] == 20
    assert stats["consistency_budget_weight"] == 1.0
    assert stats["confidence_weighted_reverse_consensus_consistency"] is False
    assert stats["v3_base_without_attention_reverse_consensus"] is True
    assert stats["cross_geometry_consistency"] is True
    assert stats["cross_geometry_consistency_weight"] == 1.0
    assert stats["cross_geometry_consistency_symmetric"] is False
    assert (
        stats["cross_geometry_consistency_direction"]
        == "attention_weighted_logit_consensus_lorentz_prototype_support_to_prototype_euclid"
    )
    assert stats["cross_geometry_table_detached"] is True
    assert stats["cross_geometry_prototype_detached"] is True
    assert stats["cross_geometry_teacher_detached"] is True
    assert stats["cross_geometry_reused_prototype_logits"] is False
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


def test_v96_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v96_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_attention_weighted_logit_consensus_prototype_support_lorentz_to_euclidean_consistency_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
