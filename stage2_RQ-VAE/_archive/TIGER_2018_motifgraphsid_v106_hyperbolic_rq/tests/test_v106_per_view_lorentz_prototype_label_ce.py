"""TDD contract tests for v106 per-view Lorentz prototype label CE."""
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


def test_v106_per_view_lorentz_prototype_label_ce_formula_and_stop_gradient():
    torch.manual_seed(1060)
    n = 9
    fused = torch.nn.functional.normalize(
        torch.randn(n, M.COORD_DIM), dim=-1
    ).requires_grad_(True)
    views = [
        torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
        for _ in range(3)
    ]
    anchors = torch.tensor([3, 4, 5])
    target_proto = torch.tensor([6, 7, 8])
    proto_ids = torch.arange(n, dtype=torch.long)
    view_masks = [
        torch.tensor([True, False, True]),
        torch.tensor([True, True, True]),
        torch.tensor([True, True, True]),
    ]
    loss = M.per_view_lorentz_prototype_label_ce_loss(
        views, fused, proto_ids, anchors, target_proto, view_masks=view_masks
    )
    with torch.no_grad():
        protos = fused.detach()[proto_ids]
        per_view = []
        for view_dir, mask in zip(views, view_masks):
            logits = -M.hyperbolic_distance_tangent_matrix(
                view_dir.detach()[anchors][mask], protos
            )
            self_mask = proto_ids.unsqueeze(0) == anchors[mask].unsqueeze(1)
            logits = logits.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
            per_view.append(F.cross_entropy(logits, target_proto[mask]))
        expected = torch.stack(per_view).mean()
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-9, rtol=0.0)
    loss.backward()
    assert fused.grad is None or float(fused.grad.abs().sum()) == 0.0
    for view_idx, view_dir in enumerate(views):
        assert view_dir.grad is not None
        mask = view_masks[view_idx]
        active = anchors[mask]
        assert float(view_dir.grad[active].abs().sum()) > 0.0
        other = torch.ones(n, dtype=torch.bool)
        other[active] = False
        assert float(view_dir.grad[other].abs().sum()) == 0.0


def test_v106_training_reduces_loss_and_reports_flags():
    rng = np.random.default_rng(1060)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = (
        M.train_attention_weighted_reverse_consensus_and_per_view_lorentz_prototype_label_ce_dual_geometry_view_fusion(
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
            seed=1060,
            device="cpu",
        )
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert (
        stats["hyperbolic_model"]
        == M.ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_PROTOTYPE_LABEL_CE_DUAL_GEOMETRY_MODEL
    )
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["reverse_consensus_consistency_space"] == "full_catalog_euclidean_logits"
    assert (
        stats["reverse_consensus_consistency_teacher_aggregation"]
        == "attention_weighted_probability_mean"
    )
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
    assert stats["teacher_attention_detached"] is True
    assert stats["live_attention_teacher_gradient"] is False
    assert stats["per_view_lorentz_prototype_label_ce"] is True
    assert stats["per_view_lorentz_prototype_label_ce_weight"] == 1.0
    assert (
        stats["per_view_lorentz_prototype_label_ce_average"]
        == "uniform_over_available_views"
    )
    assert stats["per_view_prototype_stop_gradient"] is True
    assert stats["per_view_attention_used"] is False
    assert stats["self_exclusion_prototype"] is True
    assert stats["protected_v3_v41_base_unchanged"] is True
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


def test_v106_active_trainer_identity_and_target_binding():
    assert T.ARM_NAME == "TIGER_2018_motifgraphsid_v106_hyperbolic_rq"
    source = (TREE / "train_rqvae.py").read_text(encoding="utf-8")
    assert (
        "motifgraphsid_hyperbolic_view_fusion_attention_weighted_reverse_consensus_and_per_view_lorentz_prototype_label_ce_dual_geometry"
        in source
    )
    target = T.HyperbolicTarget()
    assert target.target_space == "hyperbolic_tangent"
    assert target.coverage == 9885 / 9922
    assert target.catalog_size == 9913
    assert target.event_count == 24734
    assert target.curvature == 1.0
