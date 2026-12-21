from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from tools.stage5_runtime import service, target_worker
T = target_worker.M


ROOT = __import__("pathlib").Path(__file__).resolve().parents[3]


def _views(seed: int = 7, n: int = 6, dim: int = 4, scale: float = 1.0):
    rng = np.random.default_rng(seed)
    raw = [
        (rng.normal(size=(n, dim)) * (scale * (i + 1))).astype(np.float32)
        for i in range(3)
    ]
    masks = [np.ones(n, dtype=bool) for _ in raw]
    return raw, masks


def _tensors(raw, masks):
    return (
        [torch.tensor(x, dtype=torch.float32) for x in raw],
        [torch.tensor(m, dtype=torch.bool) for m in masks],
    )


def test_new_specs_are_registered_with_expected_mechanisms() -> None:
    for spec in ("G1_uniform", "G1", "G2", "G1_G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10", "G11", "G12", "G13"):
        assert service.SUPPORTED_SPECS[spec] == spec
        assert target_worker.SUPPORTED_SPECS[spec] == spec
        assert service._normalize_spec(spec) == (spec, spec)
    expected = {
        "G1_uniform": (True, True, None, False, False),
        "G1": (True, False, None, False, False),
        "G2": (False, False, 0.5, False, False),
        "G1_G2": (True, False, 0.5, False, False),
        "G3": (False, False, None, True, True),
        "G4": (False, False, 0.5, True, True),
        "G5": (False, False, None, True, False),
        "G6": (False, False, None, True, True),
        "G7": (False, False, None, True, True),
        "G8": (False, False, None, True, True),
        "G9": (False, False, None, True, True),
        "G10": (False, False, None, True, True),
        "G11": (False, False, None, True, True),
        "G12": (False, False, None, True, True),
        "G13": (False, False, None, True, True),
    }
    for spec, (projection_normalize, uniform, alpha, uniform_init, freeze_projections) in expected.items():
        cfg = target_worker.continuous_spec_view_config(spec)
        assert cfg["view_names"] == ("P4", "K1,3", "C4")
        assert cfg["projection_normalize"] is projection_normalize
        assert cfg["uniform_attention"] is uniform
        assert cfg["residual_alpha"] == alpha
        assert cfg["uniform_init"] is uniform_init
        assert cfg["freeze_projections"] is freeze_projections
        assert cfg["local_neighbor_k"] == (10 if spec in ("G6", "G7", "G8", "G9", "G10", "G11", "G12", "G13") else None)
        assert cfg["combine_global_correlation"] is (spec in ("G7", "G8", "G9", "G10", "G11", "G12", "G13"))
        assert cfg["global_attention"] is (spec == "G8")
        assert cfg["attention_kl_weight"] == (1.0 if spec in ("G9", "G11", "G12", "G13") else 0.0)
        assert cfg["center_logits_per_view"] is (spec == "G10")
        assert cfg["support_gated_attention"] is (spec == "G11")
        assert cfg["kl_anchor_support_only"] is (spec == "G12")
        assert cfg["kl_anchor_non_support_only"] is (spec == "G13")
    for spec in ("G", "G_uniform", "G_full"):
        cfg = target_worker.continuous_spec_view_config(spec)
        assert cfg["projection_normalize"] is False
        assert cfg.get("residual_alpha") is None


def test_stage5_view_fusion_projection_normalization_and_mask() -> None:
    raw, masks = _views(seed=11)
    masks[0][0] = False
    masks[2][1] = False
    views_t, valid_t = _tensors(raw, masks)
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4, projection_normalize=True
    )
    details = fusion.decompose(views_t, valid_t)
    projected = details["projected"]
    masks_t = details["masks"]
    for m, value in enumerate(projected):
        norm = value.norm(dim=-1)
        valid = masks_t[:, m]
        assert torch.all(norm[valid] > 0)
        assert torch.allclose(norm[valid], torch.ones_like(norm[valid]), atol=1e-5)
        assert torch.all(value[~valid] == 0)
    weights = details["weights"]
    for m in range(3):
        assert torch.allclose(
            details["weighted"][m],
            weights[:, m : m + 1] * projected[m],
            atol=1e-7,
        )
    fused_norm = details["fused"].norm(dim=-1)
    assert torch.allclose(fused_norm[details["has_any"]], torch.ones_like(fused_norm[details["has_any"]]), atol=1e-5)
    assert torch.all(details["fused"][~details["has_any"]] == 0)


def test_stage5_view_fusion_weights_sum_missing_and_single_view() -> None:
    raw, _ = _views(seed=3, n=5)
    masks = [
        np.asarray([True, True, False, False, False]),
        np.asarray([True, False, True, False, False]),
        np.asarray([True, False, True, False, False]),
    ]
    views_t, valid_t = _tensors(raw, masks)
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=0.5,
    )
    details = fusion.decompose(views_t, valid_t)
    weights = details["weights"]
    masks_t = details["masks"]
    assert torch.allclose(weights.sum(dim=1)[details["has_any"]], torch.ones(3), atol=1e-6)
    assert torch.all(weights.sum(dim=1)[~details["has_any"]] == 0)
    assert torch.all(weights[~masks_t] == 0)
    # row 1 has only P4; row 2 has K1,3+C4; row 3/4 have no available views
    assert torch.allclose(weights[1], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(weights[2, 1:].sum(), torch.tensor(1.0), atol=1e-6)
    assert weights[2, 0] == 0
    # masked view has zero weighted vector
    assert torch.all(details["weighted"][2][~masks_t[:, 2]] == 0)
    # no available view row
    assert torch.all(weights[3] == 0)
    assert torch.all(details["fused"][3] == 0)


def test_stage5_view_fusion_zero_vectors_are_finite() -> None:
    raw, masks = _views(seed=5, n=4)
    raw[0][0] = 0
    raw[1][0] = 0
    raw[2][0] = 0
    raw[0][1] = 0
    raw[1][1] = 0
    raw[2][1] = 0
    views_t, valid_t = _tensors(raw, masks)
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=0.5,
    )
    fused, has_any = fusion(views_t, valid_t)
    assert torch.isfinite(fused).all()
    assert torch.isfinite(fusion.decompose(views_t, valid_t)["weights"]).all()
    # row 0 has all-zero inputs but valid mask; stays finite and deterministic
    assert has_any[0]
    assert torch.isfinite(fused[0]).all()


def test_stage5_view_fusion_alpha_endpoints_and_manual_residual() -> None:
    raw, masks = _views(seed=17, n=6)
    views_t, valid_t = _tensors(raw, masks)
    base = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=None,
    )
    alpha_one = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=1.0,
    )
    alpha_zero = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=0.0,
    )
    half = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=0.5,
    )
    for target in (alpha_one, alpha_zero, half):
        target.load_state_dict(base.state_dict())
    y0, _ = base(views_t, valid_t)
    y1, _ = alpha_one(views_t, valid_t)
    assert torch.allclose(y0, y1, atol=1e-7, rtol=0.0)
    details = half.decompose(views_t, valid_t)
    expected = (1.0 - 0.5) / details["masks"].sum(dim=1, keepdim=True).clamp_min(1) + 0.5 * details["attention"]
    expected = expected * details["masks"].to(expected.dtype)
    assert torch.allclose(details["weights"], expected, atol=1e-7, rtol=0.0)
    # alpha=0 matches an explicit uniform average of projected views, independent of scorer weights
    d0 = alpha_zero.decompose(views_t, valid_t)
    count = d0["masks"].sum(dim=1, keepdim=True).clamp_min(1).to(d0["projected"][0].dtype)
    manual = sum(d0["projected"][m] / count for m in range(3))
    manual_norm = manual.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    manual = torch.where(d0["has_any"].unsqueeze(-1), manual / manual_norm, torch.zeros_like(manual))
    assert torch.allclose(d0["fused"], manual, atol=1e-6, rtol=0.0)
    # changing scorer weights must not change alpha=0 output
    with torch.no_grad():
        alpha_zero.scorers[0].weight.add_(10.0)
        alpha_zero.scorers[1].bias.add_(-3.0)
    d0_changed = alpha_zero.decompose(views_t, valid_t)
    assert torch.allclose(d0["fused"], d0_changed["fused"], atol=1e-7, rtol=0.0)


def test_stage5_view_fusion_gradients_finite_and_frozen_uniform_scorer_no_grad() -> None:
    raw, masks = _views(seed=19, n=5)
    views_t, valid_t = _tensors(raw, masks)
    for kwargs in (
        dict(projection_normalize=True, residual_alpha=None),
        dict(projection_normalize=False, residual_alpha=0.5),
        dict(projection_normalize=True, residual_alpha=0.5),
    ):
        fusion = target_worker.Stage5ViewFusion(
            num_views=3, view_dim=4, fusion_dim=4, **kwargs
        )
        fused, _ = fusion(views_t, valid_t)
        loss = (fused ** 2).mean()
        loss.backward()
        for parameter in fusion.parameters():
            if parameter.grad is not None:
                assert torch.isfinite(parameter.grad).all()
    uniform = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=None,
    )
    target_worker.freeze_attention_scorers(uniform)
    assert all(not p.requires_grad for s in uniform.scorers for p in s.parameters())
    fused, _ = uniform(views_t, valid_t)
    loss = (fused ** 2).mean()
    loss.backward()
    assert all(p.grad is None for s in uniform.scorers for p in s.parameters())
    details = uniform.decompose(views_t, valid_t)
    counts = details["masks"].sum(dim=1, keepdim=True).clamp_min(1).to(details["weights"].dtype)
    assert torch.allclose(details["weights"], details["masks"].to(details["weights"].dtype) / counts, atol=1e-6)


def test_stage5_view_fusion_default_matches_original_viewfusion_and_deterministic_training() -> None:
    raw, masks = _views(seed=23, n=6, dim=32)
    views_t, valid_t = _tensors(raw, masks)
    original = T.VIEW_NORMALIZE, T.FUSE_NORMALIZE
    try:
        T.VIEW_NORMALIZE = True
        T.FUSE_NORMALIZE = True
        old = target_worker.M.ViewFusion(num_views=3)
        new = target_worker.Stage5ViewFusion(
            num_views=3, projection_normalize=False, residual_alpha=None
        )
        new.load_state_dict(old.state_dict())
        y_old, m_old = old(views_t[:3], valid_t[:3])
        y_new, m_new = new(views_t, valid_t)
        assert torch.equal(m_old, m_new)
        assert torch.allclose(y_old, y_new, atol=1e-7, rtol=0.0)
    finally:
        T.VIEW_NORMALIZE, T.FUSE_NORMALIZE = original

    rng = np.random.default_rng(0)
    views = [rng.normal(size=(4, 32)).astype(np.float32) for _ in range(3)]
    valids = [np.ones(4, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(4, 4)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    np.fill_diagonal(similarity, 1.0)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    kwargs = dict(
        relation_item_ids=np.arange(4, dtype=np.int64),
        similarity=similarity,
        epochs=1, batch_size=2, event_count=4,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    for projection_normalize, residual_alpha in ((True, None), (False, 0.5), (True, 0.5)):
        first = target_worker.train_continuous_relation_fusion(
            views, valids,
            projection_normalize=projection_normalize,
            residual_alpha=residual_alpha, **kwargs,
        )
        second = target_worker.train_continuous_relation_fusion(
            views, valids,
            projection_normalize=projection_normalize,
            residual_alpha=residual_alpha, **kwargs,
        )
        assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
        assert first["fusion_stats"]["projection_normalize"] is projection_normalize
        assert first["fusion_stats"]["residual_alpha"] == residual_alpha




def test_g4_residual_uniform_warm_start_preserves_init_and_freezes_projections() -> None:
    rng = np.random.default_rng(37)
    views = [rng.normal(size=(6, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(6, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(6, 6)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(6, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=6,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g4 = target_worker.train_continuous_relation_fusion(
        views,
        valid,
        uniform_init=True,
        freeze_projections=True,
        residual_alpha=0.5,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
        **kwargs,
    )
    fs = g4["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["residual_alpha"] == 0.5
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert fs["attention_mode"] == "uniform_init_frozen_projection_adaptive"


def test_g5_uniform_init_reconstructs_uniform_and_coadapts_projections() -> None:
    rng = np.random.default_rng(43)
    views = [rng.normal(size=(6, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(6, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(6, 6)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(6, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=6,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g5_kwargs = dict(
        uniform_init=True, freeze_projections=False,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, **g5_kwargs, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, **g5_kwargs, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is False
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is False
    assert fs["attention_mode"] == "uniform_init_joint_adaptive"
    assert fs["attention_scorers_frozen"] is False
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert any(v > 0.0 for v in first["attention"]["scorer_weight_norms"].values())
    assert any(
        first["attention"]["projection_weight_norms"][name]
        != pytest.approx(value, abs=1e-7)
        for name, value in uniform["attention"]["projection_weight_norms"].items()
    )


def test_local_topk_neighbor_mask_and_contrastive_loss_are_deterministic() -> None:
    rng = np.random.default_rng(53)
    n = 12
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    np.fill_diagonal(similarity, 1.0)
    mask = target_worker.local_topk_neighbor_mask(similarity, 3)
    mask_again = target_worker.local_topk_neighbor_mask(similarity, 3)
    assert np.array_equal(mask, mask_again)
    assert mask.shape == (n, n)
    assert not np.diag(mask).any()
    assert np.all(mask.sum(axis=1) == 3)
    coords = torch.tensor(
        rng.normal(size=(n, 8)), dtype=torch.float32, requires_grad=True
    )
    mask_t = torch.as_tensor(mask, dtype=torch.bool)
    loss = target_worker.local_neighbor_contrastive_loss(
        coords, mask_t, temperature=1.0
    )
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert coords.grad is not None and bool(torch.isfinite(coords.grad).all())
    assert float(coords.grad.abs().sum()) > 0.0
    loss_again = target_worker.local_neighbor_contrastive_loss(
        coords.detach(), mask_t, temperature=1.0
    )
    assert torch.equal(loss.detach(), loss_again.detach())


def test_g7_combined_relation_loss_matches_normalized_formula() -> None:
    rng = np.random.default_rng(61)
    n = 12
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    mask = target_worker.local_topk_neighbor_mask(similarity, 3)
    coords = torch.tensor(rng.normal(size=(n, 8)), dtype=torch.float32)
    mask_t = torch.as_tensor(mask, dtype=torch.bool)
    sim_t = torch.as_tensor(similarity, dtype=torch.float32)
    mean, variance = target_worker.continuous_similarity_statistics(similarity)
    global_loss = target_worker.continuous_similarity_correlation_loss(
        coords, sim_t, mean, variance
    )
    local_loss = target_worker.local_neighbor_contrastive_loss(
        coords, mask_t, temperature=1.0
    )
    expected = global_loss + local_loss / float(math.log(n - 1))
    actual = target_worker.continuous_combined_relation_loss(
        coords,
        sim_t,
        mean,
        variance,
        mask_t,
        temperature=1.0,
    )
    assert torch.allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_g7_uniform_init_combines_global_and_local_objectives() -> None:
    rng = np.random.default_rng(67)
    n = 12
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(n, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=n,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g7_kwargs = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=10,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, **g7_kwargs, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, **g7_kwargs, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["local_neighbor_k"] == 10
    assert fs["local_neighbor_combine_global"] is True
    assert fs["relation_loss_objective"] == "global_plus_normalized_local_neighbor_contrastive"
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert any(v > 0.0 for v in first["attention"]["scorer_weight_norms"].values())
    assert "global" in first["continuous_supervision"]["definition"]
    assert "normalized" in first["continuous_supervision"]["definition"]


def test_g9_attention_kl_penalty_zero_uniform_positive_deviation_and_masked() -> None:
    rng = np.random.default_rng(79)
    n = 6
    views = [
        torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32)
        for _ in range(3)
    ]
    masks = [torch.ones(n, dtype=torch.bool) for _ in range(3)]
    masks[1][0] = False
    masks[2][1] = False
    masks[2][2] = False
    masks[0][3] = False; masks[1][3] = False; masks[2][3] = False
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=False, residual_alpha=None,
    )
    with torch.no_grad():
        for scorer in fusion.scorers:
            scorer.weight.zero_()
            scorer.bias.zero_()
    uniform_kl = target_worker.attention_uniform_kl_penalty(
        fusion, views, masks
    )
    assert torch.allclose(uniform_kl, torch.tensor(0.0), atol=1e-7)
    with torch.no_grad():
        fusion.scorers[0].bias.fill_(2.0)
    kl = target_worker.attention_uniform_kl_penalty(fusion, views, masks)
    details = fusion.decompose(views, masks)
    attention = details["attention"].detach().double()
    mask = details["masks"]
    count = mask.sum(dim=1)
    valid = details["has_any"]
    logp = torch.log(attention.clamp_min(1e-12))
    manual = (-torch.log(count.double()) - (logp * mask.double()).sum(dim=1) / count.double().clamp_min(1.0))
    manual = manual[valid].mean()
    assert kl.item() > 0.0
    assert torch.allclose(kl.double(), manual, atol=1e-5, rtol=0.0)
    # Row 3 has no available view and must not contribute to the mean.
    # Row 0 has only two available views; its uniform reference is 1/2, not 1/3.
    weights = details["weights"].detach()
    assert weights[0].sum().item() == pytest.approx(1.0, abs=1e-6)
    assert weights[0, 1].item() == 0.0
    assert torch.all(weights[3] == 0.0)


def test_g9_training_adds_unit_weight_attention_kl_anchor() -> None:
    rng = np.random.default_rng(83)
    n = 12
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(n, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=n,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    init_kwargs = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=10,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    no_anchor = target_worker.train_continuous_relation_fusion(
        views, valid, **init_kwargs, **kwargs
    )
    g9 = target_worker.train_continuous_relation_fusion(
        views, valid, attention_kl_weight=1.0, **init_kwargs, **kwargs
    )
    g9_again = target_worker.train_continuous_relation_fusion(
        views, valid, attention_kl_weight=1.0, **init_kwargs, **kwargs
    )
    fs = g9["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert fs["attention_kl_weight"] == 1.0
    assert fs["attention_kl_initial"] == pytest.approx(0.0, abs=1e-9)
    assert fs["attention_kl_final"] >= 0.0
    assert fs["relation_loss_objective"] == "global_plus_normalized_local_neighbor_contrastive_plus_attention_kl"
    assert np.array_equal(g9["coords"].view(np.uint32), g9_again["coords"].view(np.uint32))
    assert not np.array_equal(g9["coords"].view(np.uint32), no_anchor["coords"].view(np.uint32))


def test_g10_per_view_logit_centering_zero_mean_and_mask_aware() -> None:
    rng = np.random.default_rng(89)
    n = 7
    views = [
        torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32)
        for _ in range(3)
    ]
    masks = [torch.ones(n, dtype=torch.bool) for _ in range(3)]
    masks[0][2] = False
    masks[1][4] = False
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=False, residual_alpha=None,
        center_logits_per_view=True,
    )
    with torch.no_grad():
        for index, scorer in enumerate(fusion.scorers):
            scorer.weight.normal_(mean=0.0, std=0.8)
            scorer.bias.fill_(float(index + 1))
    details = fusion.decompose(views, masks)
    logits = details["logits"].detach()
    mask = details["masks"]
    for view in range(3):
        valid = mask[:, view]
        assert valid.any()
        assert abs(float(logits[valid, view].mean())) < 1e-5
        assert torch.all(logits[~valid, view] == 0.0)
    # Missing views still receive zero weight after centering.
    weights = details["weights"].detach()
    assert weights[2, 0].item() == 0.0
    assert weights[4, 1].item() == 0.0
    # Centering changes output relative to uncentered fusion with same parameters.
    other = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=False, residual_alpha=None,
    )
    other.load_state_dict(fusion.state_dict())
    d_other = other.decompose(views, masks)
    assert not torch.allclose(details["weights"], d_other["weights"], atol=1e-5)


def test_g10_training_is_deterministic_and_differs_from_g7() -> None:
    rng = np.random.default_rng(97)
    n = 12
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(n, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=n,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    common = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=10,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    g7 = target_worker.train_continuous_relation_fusion(views, valid, **common, **kwargs)
    g10 = target_worker.train_continuous_relation_fusion(
        views, valid, center_logits_per_view=True, **common, **kwargs
    )
    g10_again = target_worker.train_continuous_relation_fusion(
        views, valid, center_logits_per_view=True, **common, **kwargs
    )
    fs = g10["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["center_logits_per_view"] is True
    assert fs["attention_kl_weight"] == 0.0
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert fs["relation_loss_objective"] == "global_plus_normalized_local_neighbor_contrastive"
    assert np.array_equal(g10["coords"].view(np.uint32), g10_again["coords"].view(np.uint32))
    assert not np.array_equal(g10["coords"].view(np.uint32), g7["coords"].view(np.uint32))


def test_g11_support_gating_forces_uniform_non_support_rows() -> None:
    rng = np.random.default_rng(101)
    n = 7
    views = [
        torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32)
        for _ in range(3)
    ]
    masks = [torch.ones(n, dtype=torch.bool) for _ in range(3)]
    masks[0][2] = False
    masks[1][4] = False
    support = torch.tensor([True, True, False, True, False, False, True])
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=False, residual_alpha=None,
        support_rows=support,
    )
    with torch.no_grad():
        for index, scorer in enumerate(fusion.scorers):
            scorer.weight.normal_(mean=0.0, std=0.8)
            scorer.bias.fill_(float(index + 1))
    details = fusion.decompose(views, masks)
    weights = details["weights"].detach()
    mask = details["masks"].detach()
    for row in range(n):
        assert torch.all(weights[row][~mask[row]] == 0.0)
        if not bool(support[row]):
            count = int(mask[row].sum().item())
            if count:
                expected = mask[row].to(weights.dtype) / float(count)
                assert torch.allclose(weights[row], expected, atol=1e-7)
            else:
                assert torch.all(weights[row] == 0.0)
    # With non-zero scorers, at least one support row must differ from uniform.
    assert any(
        not torch.allclose(weights[row], mask[row].to(weights.dtype) / mask[row].sum().clamp_min(1), atol=1e-6)
        for row in torch.where(support)[0].tolist()
    )


def test_g11_training_metadata_and_non_support_uniform_weights() -> None:
    rng = np.random.default_rng(103)
    n = 12
    support_ids = np.arange(6, dtype=np.int64)
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(6, 6)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=support_ids,
        similarity=similarity,
        epochs=2, batch_size=2, event_count=6,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g11_kwargs = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=5,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        attention_kl_weight=1.0,
        support_gated_attention=True,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, **g11_kwargs, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, **g11_kwargs, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["attention_kl_weight"] == 1.0
    assert fs["support_gated_attention"] is True
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    non_support = first["attention"]["relation_non_support"]
    for name in ("P4", "K1,3", "C4"):
        assert abs(float(non_support[name]["mean"]) - 1.0 / 3.0) < 1e-6
        assert float(non_support[name]["std"]) < 1e-6


def test_g12_kl_penalty_support_row_mask_restricts_mean() -> None:
    rng = np.random.default_rng(107)
    n = 7
    views = [
        torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32)
        for _ in range(3)
    ]
    masks = [torch.ones(n, dtype=torch.bool) for _ in range(3)]
    masks[0][2] = False
    masks[1][4] = False
    masks[0][6] = False
    masks[1][6] = False
    masks[2][6] = False
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=False, residual_alpha=None,
    )
    with torch.no_grad():
        for index, scorer in enumerate(fusion.scorers):
            scorer.weight.normal_(mean=0.0, std=0.8)
            scorer.bias.fill_(float(index + 1))
    support = torch.tensor([True, True, False, True, False, False, True])
    all_kl = target_worker.attention_uniform_kl_penalty(
        fusion, views, masks
    )
    support_kl = target_worker.attention_uniform_kl_penalty(
        fusion, views, masks, row_mask=support
    )
    details = fusion.decompose(views, masks)
    attention = details["attention"].detach().double()
    mask = details["masks"]
    count = mask.sum(dim=1)
    valid = details["has_any"]
    logp = torch.log(attention.clamp_min(1e-12))
    row_kl = -torch.log(count.double()) - (logp * mask.double()).sum(dim=1) / count.double().clamp_min(1.0)
    assert torch.allclose(all_kl.double(), row_kl[valid].mean(), atol=1e-5, rtol=0.0)
    selected = valid & support
    assert torch.allclose(support_kl.double(), row_kl[selected].mean(), atol=1e-5, rtol=0.0)
    assert not torch.allclose(all_kl.double(), support_kl.double(), atol=1e-6)
    nonsupport_kl = target_worker.attention_uniform_kl_penalty(
        fusion, views, masks, row_mask=~support
    )
    assert torch.allclose(
        nonsupport_kl.double(), row_kl[valid & ~support].mean(), atol=1e-5, rtol=0.0
    )
    assert not torch.allclose(support_kl.double(), nonsupport_kl.double(), atol=1e-6)
    # No selected valid row yields finite zero without NaN.
    empty_mask = torch.tensor([False, False, False, False, False, False, True])
    empty = target_worker.attention_uniform_kl_penalty(
        fusion, views, masks, row_mask=empty_mask
    )
    assert torch.isfinite(empty)
    assert abs(float(empty)) < 1e-9


def test_g12_training_metadata_support_only_kl_and_deterministic() -> None:
    rng = np.random.default_rng(109)
    n = 12
    support_ids = np.arange(6, dtype=np.int64)
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(6, 6)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=support_ids,
        similarity=similarity,
        epochs=2, batch_size=2, event_count=6,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    common = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=5,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        attention_kl_weight=1.0,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    g9_like = target_worker.train_continuous_relation_fusion(
        views, valid, **common, **kwargs
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, kl_anchor_support_only=True, **common, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, kl_anchor_support_only=True, **common, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["attention_kl_weight"] == 1.0
    assert fs["kl_anchor_support_only"] is True
    assert fs["support_gated_attention"] is False
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert fs["attention_kl_initial"] == pytest.approx(0.0, abs=1e-9)
    assert fs["attention_kl_final"] >= 0.0
    non_support = first["attention"]["relation_non_support"]
    assert max(
        float(non_support[name]["std"])
        for name in ("P4", "K1,3", "C4")
    ) > 0.0
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert not np.array_equal(first["coords"].view(np.uint32), g9_like["coords"].view(np.uint32))


def test_g13_training_non_support_only_kl_metadata_and_deterministic() -> None:
    rng = np.random.default_rng(113)
    n = 12
    support_ids = np.arange(6, dtype=np.int64)
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(6, 6)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=support_ids,
        similarity=similarity,
        epochs=2, batch_size=2, event_count=6,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    common = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=5,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        attention_kl_weight=1.0,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    g9_like = target_worker.train_continuous_relation_fusion(
        views, valid, **common, **kwargs
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, kl_anchor_non_support_only=True, **common, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, kl_anchor_non_support_only=True, **common, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["attention_kl_weight"] == 1.0
    assert fs["kl_anchor_non_support_only"] is True
    assert fs["kl_anchor_support_only"] is False
    assert fs["support_gated_attention"] is False
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert fs["attention_kl_initial"] == pytest.approx(0.0, abs=1e-9)
    assert fs["attention_kl_final"] >= 0.0
    support_attention = first["attention"]["relation_support"]
    assert max(float(support_attention[name]["std"]) for name in ("P4", "K1,3", "C4")) > 0.0
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert not np.array_equal(first["coords"].view(np.uint32), g9_like["coords"].view(np.uint32))


def test_g8_global_attention_weights_are_item_shared_and_masked() -> None:
    rng = np.random.default_rng(71)
    n = 8
    views = [
        torch.tensor(rng.normal(size=(n, 4)), dtype=torch.float32)
        for _ in range(3)
    ]
    masks = [torch.ones(n, dtype=torch.bool) for _ in range(3)]
    masks[1][0] = False
    masks[2][3] = False
    fusion = target_worker.GlobalViewFusion(
        num_views=3, view_dim=4, fusion_dim=4
    )
    with torch.no_grad():
        fusion.global_logits.copy_(torch.tensor([0.1, -0.2, 0.3]))
    details = fusion.decompose(views, masks)
    weights = details["weights"].detach().cpu().numpy()
    assert details["weights"].shape == (n, 3)
    assert fusion.global_logits.requires_grad is True
    assert np.allclose(weights[1], weights[2], atol=1e-7)
    assert np.allclose(weights[4], weights[5], atol=1e-7)
    assert np.allclose(weights[0], weights[6], atol=0.0) is False
    full = weights[1]
    assert abs(full.sum() - 1.0) < 1e-5
    missing = weights[0]
    assert missing[1] == 0.0
    assert abs(missing.sum() - 1.0) < 1e-5


def test_g8_uniform_init_global_attention_trains_only_shared_logits() -> None:
    rng = np.random.default_rng(73)
    n = 12
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(n, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=n,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g8_kwargs = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=10,
        local_neighbor_temperature=1.0,
        combine_global_correlation=True,
        global_attention=True,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, **g8_kwargs, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, **g8_kwargs, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["global_attention"] is True
    assert fs["attention_scope"] == "global_views"
    assert fs["relation_loss_objective"] == "global_plus_normalized_local_neighbor_contrastive"
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert isinstance(fs["global_logits"], dict)
    assert set(fs["global_logits"]) == {"P4", "K1,3", "C4"}
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert any(abs(float(v)) > 0.0 for v in fs["global_logits"].values())


def test_g6_uniform_init_local_neighbor_preservation_freezes_projections() -> None:
    rng = np.random.default_rng(59)
    n = 12
    views = [rng.normal(size=(n, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(n, n)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(n, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=n,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g6_kwargs = dict(
        uniform_init=True,
        freeze_projections=True,
        local_neighbor_k=10,
        local_neighbor_temperature=1.0,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, **g6_kwargs, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, **g6_kwargs, **kwargs
    )
    fs = first["fusion_stats"]
    assert fs["uniform_init"] is True
    assert fs["freeze_projections"] is True
    assert fs["local_neighbor_k"] == 10
    assert fs["local_neighbor_temperature"] == 1.0
    assert fs["relation_loss_objective"] == "local_topk_neighbor_contrastive"
    assert fs["uniform_reference_exact_equal"] is True
    assert fs["adaptive_init_exact_equal"] is True
    assert fs["projection_weights_unchanged"] is True
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert any(v > 0.0 for v in first["attention"]["scorer_weight_norms"].values())
    assert "top-10" in first["continuous_supervision"]["definition"]


def test_g3_uniform_init_reconstructs_uniform_and_freezes_projections() -> None:
    rng = np.random.default_rng(31)
    views = [rng.normal(size=(6, 32)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(6, dtype=bool) for _ in range(3)]
    base = rng.normal(size=(6, 6)).astype(np.float32)
    similarity = 0.5 * (base + base.T)
    similarity = np.clip(similarity, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(similarity, 1.0)
    kwargs = dict(
        relation_item_ids=np.arange(6, dtype=np.int64),
        similarity=similarity,
        epochs=2, batch_size=2, event_count=6,
        lr=1e-3, weight_decay=1e-4, seed=42, relation_seed=42, device="cpu",
    )
    uniform = target_worker.train_continuous_relation_fusion(
        views, valid, uniform_attention=True, **kwargs
    )
    g3_kwargs = dict(
        uniform_init=True, freeze_projections=True,
        uniform_reference_coords=uniform["coords"],
        uniform_reference_valid=uniform["valid"],
        uniform_reference_path="synthetic_uniform_target.npz",
        uniform_reference_sha256="0" * 64,
    )
    first = target_worker.train_continuous_relation_fusion(
        views, valid, **g3_kwargs, **kwargs
    )
    second = target_worker.train_continuous_relation_fusion(
        views, valid, **g3_kwargs, **kwargs
    )
    features = first["fusion_stats"]
    assert features["uniform_init"] is True
    assert features["freeze_projections"] is True
    assert features["uniform_reference_exact_equal"] is True
    assert features["adaptive_init_exact_equal"] is True
    assert features["projection_weights_unchanged"] is True
    assert features["uniform_attention"] is False
    assert features["attention_scorers_frozen"] is False
    assert np.array_equal(first["coords"].view(np.uint32), second["coords"].view(np.uint32))
    assert any(v > 0.0 for v in first["attention"]["scorer_weight_norms"].values())
    for name, value in uniform["attention"]["projection_weight_norms"].items():
        assert first["attention"]["projection_weight_norms"][name] == pytest.approx(value, abs=1e-6)
    bad = uniform["coords"].copy()
    bad[0, 0] += 1.0
    with pytest.raises(RuntimeError, match="uniform reference"):
        target_worker.train_continuous_relation_fusion(
            views, valid, **{**g3_kwargs, "uniform_reference_coords": bad}, **kwargs
        )


def test_diagnostics_include_effective_weights_vector_norms_and_strata() -> None:
    raw, masks = _views(seed=29, n=8)
    masks[0][0] = False
    masks[2][1] = False
    views_t, valid_t = _tensors(raw, masks)
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=0.5,
    )
    diag = target_worker.attention_diagnostics(
        fusion, views_t, valid_t,
        support_item_ids=np.asarray([0, 2, 3], dtype=np.int64),
        view_names=("P4", "K1,3", "C4"),
    )
    assert diag["valid_rows"] == 8
    assert diag["relation_support_valid_rows"] == 3
    assert "effective_valid" in diag
    assert "effective_relation_support" in diag
    assert "effective_relation_non_support" in diag
    assert "by_available_views" in diag
    assert "vector_norm_diagnostics" in diag
    assert diag["attention_entropy"]["valid"]["mean"] >= 0.0
    for summary in diag["effective_valid"].values():
        assert summary["mean"] is not None
        assert summary["std"] is not None
        assert 0.0 <= summary["mean"] <= 1.0
    vn = diag["vector_norm_diagnostics"]
    for stratum in ("valid", "relation_support", "relation_non_support"):
        assert stratum in vn
        assert "weighted_vector_norm_share" in vn[stratum]
        assert "cancellation_ratio" in vn[stratum]
        assert "pre_fuse_norm" in vn[stratum]
        assert "post_fuse_norm" in vn[stratum]
    assert sum(entry["count"] for entry in diag["by_available_views"].values()) == 8


def test_full_view_projection_normalization_equivalence() -> None:
    rng = np.random.default_rng(31)
    raw = [rng.normal(size=(5, 4)).astype(np.float32)]
    marks = [np.ones(5, dtype=bool)]
    views_t, valid_t = _tensors(raw, marks)
    plain = target_worker.Stage5ViewFusion(
        num_views=1, view_dim=4, fusion_dim=4,
        projection_normalize=False, residual_alpha=None,
    )
    normalized = target_worker.Stage5ViewFusion(
        num_views=1, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=None,
    )
    normalized.load_state_dict(plain.state_dict())
    y_plain, _ = plain(views_t, valid_t)
    y_norm, _ = normalized(views_t, valid_t)
    assert torch.allclose(y_plain, y_norm, atol=1e-6, rtol=0.0)


def test_view_masking_diagnostics_reports_per_view_effect() -> None:
    raw, masks = _views(seed=37, n=8)
    views_t, valid_t = _tensors(raw, masks)
    fusion = target_worker.Stage5ViewFusion(
        num_views=3, view_dim=4, fusion_dim=4,
        projection_normalize=True, residual_alpha=0.5,
    )
    base = np.random.default_rng(37).normal(size=(8, 8)).astype(np.float32)
    sim = 0.5 * (base + base.T)
    np.fill_diagonal(sim, 1.0)
    sim = np.clip(sim, 0.0, 1.0).astype(np.float32)
    out = target_worker.view_masking_diagnostics(
        fusion, views_t, valid_t,
        relation_item_ids=np.arange(8, dtype=np.int64),
        similarity=sim,
        view_names=("P4", "K1,3", "C4"),
    )
    assert set(out) >= {"P4", "K1,3", "C4"}
    for name in ("P4", "K1,3", "C4"):
        entry = out[name]
        assert entry["affected_items"] == 8
        assert entry["remaining_valid_items"] == 8
        assert entry["mean_l2_shift"] >= 0.0
        assert -1.0 <= entry["mean_cosine_with_full"] <= 1.0
        assert entry["relation_loss_masked"] is not None
        assert np.isfinite(entry["relation_loss_masked"])
