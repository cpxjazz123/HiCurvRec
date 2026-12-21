"""TDD contract tests for v85 dual-support unit-budget attention-consensus mixture."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v85_dual_support_attention_mixture_loss_exact_and_stop_gradient():
    torch.manual_seed(85)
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
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    table_rows = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    anchors = torch.tensor([3, 4, 5])

    loss = M.dual_support_attention_reverse_consensus_unit_budget_mixture_loss(
        fused, views, attention, candidates, anchors, prototype_ids, table_rows
    )

    with torch.no_grad():
        anchor_live = fused[anchors]
        probe_all = candidates.detach()
        weights = attention.detach()[anchors]
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        # Full-catalog v41 component (no self mask).
        view_probs_full = torch.stack(
            [
                torch.softmax(view_dir.detach()[anchors] @ probe_all.T, dim=1)
                for view_dir in views
            ],
            dim=1,
        )
        teacher_full = (weights.unsqueeze(-1) * view_probs_full).sum(dim=1)
        student_log_probs_full = torch.log_softmax(anchor_live @ probe_all.T, dim=1)
        kl_full = (
            teacher_full
            * (
                torch.log(teacher_full.clamp_min(1e-12))
                - student_log_probs_full
            )
        ).sum(dim=1).mean()
        # Prototype-support self-excluded v84 component.
        self_mask = prototype_ids.unsqueeze(0) == anchors.unsqueeze(1)
        probe_proto = probe_all[table_rows]
        view_probs_proto = torch.stack(
            [
                torch.softmax(
                    (view_dir.detach()[anchors] @ probe_proto.T).masked_fill(
                        self_mask, M.NO_SELF_LOGIT
                    ),
                    dim=1,
                )
                for view_dir in views
            ],
            dim=1,
        )
        teacher_proto = (weights.unsqueeze(-1) * view_probs_proto).sum(dim=1)
        student_logits_proto = (anchor_live @ probe_proto.T).masked_fill(
            self_mask, M.NO_SELF_LOGIT
        )
        kl_proto = (
            teacher_proto
            * (
                torch.log(teacher_proto.clamp_min(1e-12))
                - torch.log_softmax(student_logits_proto, dim=1)
            )
        ).sum(dim=1).mean()
        expected = 0.5 * kl_full + 0.5 * kl_proto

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


def test_v85_dual_support_attention_mixture_training_reduces_loss():
    rng = np.random.default_rng(850)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_dual_support_attention_reverse_consensus_dual_geometry_view_fusion(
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
            seed=850,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.DUAL_SUPPORT_ATTENTION_REVERSE_CONSENSUS_UNIT_BUDGET_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["dual_support_attention_reverse_consensus_equal_mixture"] is True
    assert stats["consistency_budget_weight"] == 1.0
    assert stats["consistency_mixture_full_catalog_weight"] == 0.5
    assert stats["consistency_mixture_prototype_support_weight"] == 0.5
    assert stats["full_catalog_attention_reverse_consensus"] is True
    assert stats["prototype_support_self_excluded_attention_reverse_consensus"] is True
    assert stats["full_catalog_reverse_consensus_self_exclusion"] is False
    assert stats["prototype_support_reverse_consensus_self_exclusion"] is True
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


def test_v85_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v85_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_dual_support_attention_reverse_consensus_unit_budget_mixture_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
