"""TDD contract tests for v102 label-supervised bounded-tanh Lorentz candidate-table CE."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v102_lorentz_candidate_table_label_logits_formula_and_live_gradients():
    torch.manual_seed(1020)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    candidates = torch.randn(n, M.COORD_DIM, requires_grad=True)
    anchors = torch.tensor([3, 4, 5])

    logits = M.bounded_tanh_radial_lorentz_candidate_table_logits(
        fused, candidates, anchors
    )

    with torch.no_grad():
        probe = candidates.detach()
        norms = probe.norm(dim=1, keepdim=True).clamp_min(1e-12)
        bounded = probe * (torch.tanh(norms) / norms)
        assert float(bounded.norm(dim=1).max()) < 1.0
        expected = -M.hyperbolic_distance_tangent_matrix(fused[anchors], bounded)

    assert logits.shape == (anchors.numel(), n)
    assert bool(torch.isfinite(logits).all())
    assert torch.allclose(logits, expected, atol=1e-9, rtol=0.0)
    targets = torch.tensor([1, 2, 0])
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
    assert candidates.grad is not None
    assert float(candidates.grad.abs().sum()) > 0.0


def test_v102_training_reduces_loss_and_reports_flags():
    rng = np.random.default_rng(1020)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_reverse_consensus_bounded_tanh_lorentz_candidate_table_ce_dual_geometry_view_fusion(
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
            seed=1020,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.BOUNDED_TANH_RADIAL_LORENTZ_CANDIDATE_TABLE_LABEL_CE_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is False
    assert stats["old_stop_gradient_prototype_ce_removed"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert (
        stats["reverse_consensus_consistency_space"]
        == "full_catalog_euclidean_logits"
    )
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "attention_weighted_probability_mean"
    )
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["attention_weighted_teacher"] is True
    assert stats["logit_consensus_teacher"] is False
    assert stats["reverse_consensus_self_exclusion"] is False
    assert stats["consistency_budget_weight"] == 1.0
    assert stats["confidence_weighted_reverse_consensus_consistency"] is False
    assert stats["v3_base_without_attention_reverse_consensus"] is False
    assert stats["cross_geometry_consistency"] is False
    assert stats["self_exclusion_euclidean"] is False
    assert stats["self_exclusion_prototype"] is False
    assert stats["prototype_weight"] == 0.0
    assert stats["lorentz_label_ce"] is True
    assert stats["lorentz_label_ce_weight"] == 1.0
    assert stats["lorentz_label_ce_support"] == n
    assert stats["lorentz_label_ce_self_exclusion"] is False
    assert stats["lorentz_candidate_prototype_source"] == "live_candidate_table"
    assert stats["lorentz_candidate_prototypes_bounded_tanh_radial"] is True
    assert stats["lorentz_candidate_prototypes_live"] is True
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


def test_v102_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v102_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_attention_weighted_reverse_consensus_and_bounded_tanh_lorentz_candidate_table_label_ce_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
