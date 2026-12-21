"""TDD contract tests for v88 target-aware self-excluded main Euclidean CE plus v87 self-excluded consensus."""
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


def test_v88_target_aware_self_excluded_main_euclidean_ce_exact_and_gradient():
    torch.manual_seed(880)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(n, M.COORD_DIM))
    anchors = torch.tensor([3, 4, 5])
    anchor_columns = torch.tensor([8, 0, 2])
    targets = torch.tensor([0, 4, 5])
    loss = M.self_excluded_full_catalog_euclidean_cross_entropy(
        fused[anchors], candidates, targets, anchor_columns
    )
    logits = fused[anchors] @ candidates.T
    rows = torch.arange(anchors.shape[0])
    logits[rows, anchor_columns] = float("-inf")
    expected = F.cross_entropy(logits, targets)
    assert torch.allclose(loss, expected, atol=1e-10, rtol=0.0)
    loss.backward()
    assert fused.grad is not None and float(fused.grad[anchors].abs().sum()) > 0.0
    assert candidates.grad is not None and float(candidates.grad.abs().sum()) > 0.0


def test_v88_target_equal_anchor_keeps_self_logit_finite():
    torch.manual_seed(881)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(n, M.COORD_DIM))
    anchors = torch.tensor([0, 1, 2])
    anchor_columns = torch.tensor([0, 1, 2])
    targets = torch.tensor([0, 4, 5])
    loss = M.self_excluded_full_catalog_euclidean_cross_entropy(
        fused[anchors], candidates, targets, anchor_columns
    )
    logits = fused[anchors] @ candidates.T
    rows = torch.arange(anchors.shape[0])
    logits[rows[1:], anchor_columns[1:]] = float("-inf")
    expected = F.cross_entropy(logits, targets)
    assert bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-10, rtol=0.0)


def test_v88_self_excluded_main_and_attention_training_reduces_loss():
    rng = np.random.default_rng(880)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_self_excluded_full_catalog_euclidean_and_attention_reverse_consensus_dual_geometry_view_fusion(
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
            seed=880,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.SELF_EXCLUDED_FULL_CATALOG_EUCLIDEAN_AND_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert (
        stats["reverse_consensus_consistency_space"]
        == "full_catalog_euclidean_logits_self_excluded"
    )
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["self_excluded_full_catalog_attention_reverse_consensus"] is True
    assert stats["full_catalog_reverse_consensus_self_exclusion"] is True
    assert stats["self_excluded_full_catalog_euclidean_cross_entropy"] is True
    assert stats["target_aware_identity_self_mask"] is True
    assert stats["self_exclusion_euclidean"] is True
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


def test_v88_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v88_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_self_excluded_full_catalog_euclidean_and_attention_reverse_consensus_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
