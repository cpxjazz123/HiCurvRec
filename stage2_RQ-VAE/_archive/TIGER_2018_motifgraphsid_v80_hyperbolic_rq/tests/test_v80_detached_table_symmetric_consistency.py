"""TDD contract tests for v80 detached-table symmetric bidirectional consistency."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
import train_rqvae as T  # noqa: E402


def test_v80_detached_table_symmetric_consistency_loss_exact_and_stop_gradient():
    torch.manual_seed(80)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(n, M.COORD_DIM))
    prototype_ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    table_rows = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    anchors = torch.tensor([3, 4, 5])

    loss = M.cross_geometry_detached_table_symmetric_consistency_loss(
        fused, anchors, candidates, prototype_ids, table_rows
    )

    with torch.no_grad():
        anchor_live = fused[anchors]
        table_logits = anchor_live @ candidates.detach()[table_rows].T
        self_mask = prototype_ids.unsqueeze(0) == anchors.unsqueeze(1)
        table_logits = table_logits.masked_fill(self_mask, M.NO_SELF_LOGIT)
        prototype_logits = -M.hyperbolic_distance_tangent_matrix(
            anchor_live, fused.detach()[prototype_ids]
        )
        prototype_logits = prototype_logits.masked_fill(self_mask, M.NO_SELF_LOGIT)
        p_table = torch.softmax(table_logits, dim=1)
        p_proto = torch.softmax(prototype_logits, dim=1)
        kl_proto_to_table = (
            p_proto
            * (
                torch.log(p_proto.clamp_min(1e-12))
                - torch.log_softmax(table_logits, dim=1)
            )
        ).sum(dim=1).mean()
        kl_table_to_proto = (
            p_table
            * (
                torch.log(p_table.clamp_min(1e-12))
                - torch.log_softmax(prototype_logits, dim=1)
            )
        ).sum(dim=1).mean()
        expected = 0.5 * (kl_proto_to_table + kl_table_to_proto)

    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-10, rtol=0.0)
    loss.backward()
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
    # Candidate-table probe and Lorentz prototypes are detached in both
    # directions: only live fused anchor rows receive consistency gradients.
    assert candidates.grad is None or float(candidates.grad.abs().sum()) == 0.0


def test_v80_detached_table_symmetric_consensus_training_reduces_loss():
    rng = np.random.default_rng(800)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_detached_table_symmetric_consistency_dual_geometry_view_fusion(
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
            seed=800,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.DETACHED_TABLE_SYMMETRIC_CONSISTENCY_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["cross_geometry_consistency"] is True
    assert stats["cross_geometry_consistency_weight"] == 1.0
    assert stats["cross_geometry_consistency_symmetric"] is True
    assert (
        stats["cross_geometry_consistency_direction"]
        == "detached_table_symmetric_bidirectional"
    )
    assert (
        stats["cross_geometry_consistency_space"]
        == "valid_prototype_catalog_euclidean_vs_lorentz"
    )
    assert stats["cross_geometry_table_detached"] is True
    assert stats["cross_geometry_prototype_detached"] is True
    assert stats["cross_geometry_teacher_detached"] is True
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


def test_v80_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v80_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_detached_table_symmetric_bidirectional_consistency_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
