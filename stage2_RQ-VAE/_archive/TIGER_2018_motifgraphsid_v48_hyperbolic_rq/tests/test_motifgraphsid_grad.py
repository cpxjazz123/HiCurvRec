"""Gradient-path tests for MotifGraphSID v11 radial-only hyperbolic ranking and readout."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import motifgraphsid as M  # noqa: E402
from model import RQVAE  # noqa: E402
from losses import build_loss  # noqa: E402


def _cfg():
    return SimpleNamespace(
        hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1,
    )


def _model_and_batch(seed: int = 0):
    torch.manual_seed(seed)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(6, 8)
    return model, x


def test_cumulative_quantized_forward_value_and_ste_backward():
    model, x = _model_and_batch()
    reconstructed, quant_parts, unused, tokens, quantized = model(x, return_quantized=True)
    assert reconstructed.shape == (6, 8)
    assert quantized.shape == (6, 8)
    assert len(quant_parts) == 3
    expected = sum(model.rq.vq_layers[level].embed_code(tokens[:, level]) for level in range(3))
    assert torch.allclose(quantized, expected, atol=1e-5, rtol=0.0)
    loss = reconstructed.square().mean() + quantized.square().mean()
    loss.backward()
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)
    assert all(torch.isfinite(g).all() for g in encoder_grads)


def test_structure_distillation_loss_reaches_readout_and_encoder():
    model, x = _model_and_batch(seed=3)
    criterion = build_loss(_cfg())
    reconstructed, quant_parts, _, _, quantized = model(x, return_quantized=True)
    rq_loss, _ = criterion(reconstructed, x, quant_parts)
    head = M.build_readout(8, 8)
    target = torch.randn(6, 8)
    valid = torch.tensor([True, True, False, True, False, True])
    aux = M.structure_distillation_loss(head, quantized, target, valid, weight=0.05)
    total = rq_loss + aux
    assert total.requires_grad and total.grad_fn is not None
    total.backward()
    head_grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert head_grads and all(torch.isfinite(g).all() for g in head_grads)
    assert any(float(g.abs().sum()) > 0 for g in head_grads)
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)
    head_zero = M.build_readout(8, 8)
    for parameter in head_zero.parameters():
        parameter.grad = None
    aux_valid_only = M.structure_distillation_loss(
        head_zero, quantized[:2], target[:2], torch.ones(2, dtype=torch.bool), weight=0.05
    )
    aux_masked = M.structure_distillation_loss(
        head_zero, quantized, target, torch.tensor([True, True, False, False, False, False]),
        weight=0.05,
    )
    assert torch.allclose(aux_valid_only, aux_masked, atol=1e-6, rtol=0.0)


def test_structure_loss_is_disabled_with_zero_weight_and_empty_mask():
    model, x = _model_and_batch(seed=5)
    _, _, _, _, quantized = model(x, return_quantized=True)
    head = M.build_readout(8, 8)
    target = torch.randn(6, 8)
    valid = torch.ones(6, dtype=torch.bool)
    zero = M.structure_distillation_loss(head, quantized, target, valid, weight=0.0)
    assert float(zero.detach()) == 0.0
    empty = M.structure_distillation_loss(head, quantized, target, torch.zeros(6, dtype=torch.bool), weight=0.05)
    assert float(empty.detach()) == 0.0
    empty.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in head.parameters())


def test_huber_formula_matches_reference():
    class Identity(torch.nn.Module):
        def forward(self, value):
            return value

    prediction = torch.tensor([0.0, 2.0])
    target = torch.tensor([1.0, 2.0])
    valid = torch.tensor([True, True])
    loss = M.structure_distillation_loss(
        Identity(), prediction, target, valid, weight=1.0, delta=1.0
    )
    assert torch.allclose(loss, torch.tensor(0.5) / 2.0)


def test_ranking_fusion_and_candidate_embedding_receive_nonzero_gradients():
    torch.manual_seed(7)
    fusion = M.ViewFusion()
    candidates = torch.nn.Embedding(12, M.FUSION_DIM)
    torch.nn.init.xavier_normal_(candidates.weight)
    views = [torch.randn(20, M.VIEW_DIM) for _ in range(3)]
    valid = [
        torch.ones(20, dtype=torch.bool),
        torch.tensor([i % 2 == 0 for i in range(20)]),
        torch.tensor([i % 3 == 0 for i in range(20)]),
    ]
    z, _ = fusion(views, valid)
    anchors = torch.tensor([0, 1, 2, 3, 4, 5])
    targets = torch.tensor([4, 5, 6, 7, 8, 9])
    logits = z[anchors] @ candidates.weight.t()
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    for projection in fusion.projections:
        assert projection.weight.grad is not None
        assert float(projection.weight.grad.abs().sum()) > 0
    for scorer in fusion.scorers:
        assert scorer.weight.grad is not None
        assert float(scorer.weight.grad.abs().sum()) > 0
    assert candidates.weight.grad is not None
    assert float(candidates.weight.grad.abs().sum()) > 0
    assert bool(torch.isfinite(loss))


def test_hyperbolic_geometry_roundtrip_and_distance():
    torch.manual_seed(13)
    tangent = torch.randn(6, 8) * 1.5
    point = M.expmap0(tangent)
    assert point.shape == (6, 9)
    minkowski = -point[:, :1].square() + point[:, 1:].square().sum(dim=-1, keepdim=True)
    assert torch.allclose(minkowski, torch.full_like(minkowski, -1.0), atol=1e-9, rtol=0.0)
    recovered = M.logmap0(point)
    assert torch.allclose(recovered, tangent.to(point.dtype), atol=1e-5, rtol=1e-5)
    distances = M.hyperbolic_distance_matrix(point, point)
    assert torch.allclose(
        torch.diagonal(distances), torch.zeros_like(torch.diagonal(distances)), atol=1e-5, rtol=0.0
    )
    assert torch.allclose(distances, distances.T, atol=1e-6, rtol=0.0)
    assert torch.all(distances >= 0.0)
    # Direction/radius-based stable distance matches the Lorentz inner product.
    reference = torch.acosh(
        (-M.lorentz_inner_matrix(point, point)).clamp_min(1.0)
    )
    tangent_distances = M.hyperbolic_distance_tangent_matrix(tangent, tangent)
    assert torch.allclose(tangent_distances, reference.to(tangent_distances.dtype), atol=1e-4, rtol=1e-4)
    assert torch.all(torch.isfinite(tangent_distances))
    assert torch.allclose(tangent_distances, tangent_distances.T, atol=1e-5, rtol=0.0)


def test_hyperbolic_ranking_logits_mask_anchor_self_and_backprop_to_residual():
    base = torch.randn(10, 6)
    residual = torch.zeros(10, 6, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    candidates = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    logits = M.hyperbolic_ranking_logits(
        base, residual, anchors, candidates, self_logit=M.NO_SELF_LOGIT
    )
    assert logits.shape == (4, 10)
    for row, anchor in enumerate(anchors.tolist()):
        assert float(logits[row, anchor].detach()) <= -1.0e8
    targets = torch.tensor([4, 5, 6, 7])
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    assert residual.grad is not None
    assert bool(torch.isfinite(residual.grad).all())
    assert float(residual.grad.abs().sum()) > 0


def test_radial_hyperbolic_logits_mask_self_and_backprop_to_log_radius():
    torch.manual_seed(41)
    base = torch.nn.functional.normalize(torch.randn(8, M.COORD_DIM), dim=-1)
    log_radius = torch.zeros(8, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    candidates = torch.arange(8)
    logits = M.radial_hyperbolic_logits(base, log_radius, anchors, candidates)
    assert logits.shape == (4, 8)
    for row, anchor in enumerate(anchors.tolist()):
        assert float(logits[row, anchor].detach()) <= -1.0e8
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert log_radius.grad is not None and bool(torch.isfinite(log_radius.grad).all())
    assert float(log_radius.grad.abs().sum()) > 0


def test_canonicalize_tangent_coords_scales_mean_radius_and_preserves_directions():
    rng = np.random.default_rng(47)
    coords = rng.normal(size=(6, M.COORD_DIM)).astype(np.float32)
    radii = np.asarray([0.5, 1.0, 2.0, 4.0, 0.25], dtype=np.float32)
    valid = np.asarray([False, True, True, True, True, True])
    directions = coords[valid] / np.linalg.norm(coords[valid], axis=1, keepdims=True)
    coords[valid] = directions * radii[:, None]
    coords[0] = 0.0
    canonical, info = M.canonicalize_tangent_coords(coords, valid, target_mean_norm=1.0)
    assert canonical.shape == coords.shape
    assert np.all(canonical[~valid] == 0.0)
    canonical_norms = np.linalg.norm(canonical[valid], axis=1)
    assert np.isclose(float(canonical_norms.mean()), 1.0, atol=1e-5, rtol=0.0)
    canonical_directions = canonical[valid] / canonical_norms[:, None]
    assert np.allclose(canonical_directions, directions, atol=1e-5, rtol=0.0)
    assert np.isclose(info["mean_radius_pre_scale"], float(np.mean(radii)), atol=1e-6, rtol=0.0)
    assert np.isclose(info["canonical_tangent_scale"], 1.0 / float(np.mean(radii)), atol=1e-6, rtol=0.0)
    assert np.isclose(info["mean_radius_post_scale"], float(canonical_norms.mean()), atol=1e-6, rtol=0.0)


def test_radial_base_additive_hyperbolic_logits_scales_base_only_and_backprops():
    torch.manual_seed(63)
    base = torch.nn.functional.normalize(torch.randn(8, M.COORD_DIM), dim=-1)
    residual = torch.randn(8, M.COORD_DIM) * 0.25
    residual.requires_grad_(True)
    log_radius = torch.linspace(-0.4, 0.7, 8, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    candidates = torch.arange(8)
    logits = M.radial_base_additive_hyperbolic_logits(
        base, residual, log_radius, anchors, candidates
    )
    tangent = base * torch.exp(log_radius).unsqueeze(-1) + residual
    expected = -M.hyperbolic_distance_tangent_matrix(tangent[anchors], tangent[candidates])
    self_mask = candidates.unsqueeze(0) == anchors.unsqueeze(1)
    expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-6, rtol=0.0)
    nonzero_residual = torch.nn.functional.normalize(base + 0.5 * residual, dim=-1)
    other = base * torch.exp(log_radius).unsqueeze(-1) + nonzero_residual * 0.5
    other_logits = -M.hyperbolic_distance_tangent_matrix(other[anchors], other[candidates])
    other_logits = other_logits.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert not torch.allclose(logits, other_logits)
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert residual.grad is not None and bool(torch.isfinite(residual.grad).all())
    assert log_radius.grad is not None and bool(torch.isfinite(log_radius.grad).all())
    assert float(residual.grad.abs().sum()) > 0
    assert float(log_radius.grad.abs().sum()) > 0


def test_radial_base_additive_ranking_reduces_loss_and_exports_coords():
    rng = np.random.default_rng(67)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(1, n, dtype=np.int64)
    anchors = np.arange(1, n, dtype=np.int64)
    targets = 1 + ((np.arange(n - 1) + 1) % (n - 1))
    coords, stats = M.train_hyperbolic_radial_base_additive(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.RADIAL_BASE_ADDITIVE_MODEL
    assert stats["curvature"] == M.CURVATURE
    assert stats["self_exclusion"] is True
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()
    assert np.all(np.linalg.norm(coords[valid], axis=1) > 0)
    assert np.isfinite(stats["residual_norm_mean"])
    assert np.isfinite(stats["log_radius_mean"])


def test_additive_disentangled_hyperbolic_logits_preserves_additive_vectors_and_gradients():
    torch.manual_seed(57)
    base = torch.nn.functional.normalize(torch.randn(8, M.COORD_DIM), dim=-1)
    residual = torch.randn(8, M.COORD_DIM) * 0.25
    residual.requires_grad_(True)
    log_radius = torch.zeros(8, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    candidates = torch.arange(8)
    logits = M.additive_disentangled_hyperbolic_logits(
        base, residual, log_radius, anchors, candidates
    )
    tangent = base + residual
    expected = -M.hyperbolic_distance_tangent_matrix(tangent[anchors], tangent[candidates])
    self_mask = candidates.unsqueeze(0) == anchors.unsqueeze(1)
    expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-6, rtol=0.0)
    for row, anchor in enumerate(anchors.tolist()):
        assert float(logits[row, anchor].detach()) <= -1.0e8
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert residual.grad is not None and bool(torch.isfinite(residual.grad).all())
    assert log_radius.grad is not None and bool(torch.isfinite(log_radius.grad).all())
    assert float(residual.grad.abs().sum()) > 0
    assert float(log_radius.grad.abs().sum()) > 0


def test_additive_disentangled_ranking_reduces_loss_and_exports_coords():
    rng = np.random.default_rng(61)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(1, n, dtype=np.int64)
    anchors = np.arange(1, n, dtype=np.int64)
    targets = 1 + ((np.arange(n - 1) + 1) % (n - 1))
    coords, stats = M.train_hyperbolic_additive_disentangled(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.ADDITIVE_DISENTANGLED_MODEL
    assert stats["curvature"] == M.CURVATURE
    assert stats["self_exclusion"] is True
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()
    assert np.all(np.linalg.norm(coords[valid], axis=1) > 0)
    assert stats["residual_norm_mean"] >= 0.0
    assert np.isfinite(stats["log_radius_mean"])


def test_disentangled_hyperbolic_logits_mask_self_and_backprop_to_residual_and_radius():
    torch.manual_seed(51)
    base = torch.nn.functional.normalize(torch.randn(8, M.COORD_DIM), dim=-1)
    residual = torch.zeros_like(base, requires_grad=True)
    log_radius = torch.zeros(8, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    candidates = torch.arange(8)
    logits = M.disentangled_hyperbolic_logits(
        base, residual, log_radius, anchors, candidates
    )
    assert logits.shape == (4, 8)
    for row, anchor in enumerate(anchors.tolist()):
        assert float(logits[row, anchor].detach()) <= -1.0e8
    baseline = M.radial_hyperbolic_logits(base, torch.zeros(8), anchors, candidates)
    assert torch.allclose(logits, baseline, atol=1e-6, rtol=0.0)
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert residual.grad is not None and bool(torch.isfinite(residual.grad).all())
    assert log_radius.grad is not None and bool(torch.isfinite(log_radius.grad).all())
    assert float(residual.grad.abs().sum()) > 0
    assert float(log_radius.grad.abs().sum()) > 0


def test_disentangled_hyperbolic_ranking_reduces_loss_and_exports_coords():
    rng = np.random.default_rng(59)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(1, n, dtype=np.int64)
    anchors = np.arange(1, n, dtype=np.int64)
    targets = 1 + ((np.arange(n - 1) + 1) % (n - 1))
    coords, stats = M.train_hyperbolic_disentangled(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.DISENTANGLED_MODEL
    assert stats["curvature"] == M.CURVATURE
    assert stats["self_exclusion"] is True
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()
    assert np.all(np.linalg.norm(coords[valid], axis=1) > 0)
    assert stats["residual_norm_mean"] >= 0.0
    assert np.isfinite(stats["log_radius_mean"])


def test_candidate_radial_hyperbolic_logits_mask_self_and_backprop_to_log_radius():
    torch.manual_seed(49)
    base = torch.nn.functional.normalize(torch.randn(8, M.COORD_DIM), dim=-1)
    log_radius = torch.zeros(8, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    candidates = torch.arange(8)
    logits = M.candidate_radial_hyperbolic_logits(base, log_radius, anchors, candidates)
    assert logits.shape == (4, 8)
    for row, anchor in enumerate(anchors.tolist()):
        assert float(logits[row, anchor].detach()) <= -1.0e8
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert log_radius.grad is not None and bool(torch.isfinite(log_radius.grad).all())
    assert float(log_radius.grad.abs().sum()) > 0


def test_candidate_radial_ranking_reduces_loss_and_exports_coords():
    rng = np.random.default_rng(53)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(1, n, dtype=np.int64)
    anchors = np.arange(1, n, dtype=np.int64)
    targets = 1 + ((np.arange(n - 1) + 1) % (n - 1))
    coords, stats = M.train_hyperbolic_candidate_radial(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.CANDIDATE_RADIAL_MODEL
    assert stats["curvature"] == M.CURVATURE
    assert stats["self_exclusion"] is True
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()
    assert np.all(np.linalg.norm(coords[valid], axis=1) > 0)


def test_radial_hyperbolic_ranking_reduces_loss_and_exports_coords():
    rng = np.random.default_rng(43)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(1, n, dtype=np.int64)
    anchors = np.arange(1, n, dtype=np.int64)
    targets = 1 + ((np.arange(n - 1) + 1) % (n - 1))
    coords, stats = M.train_hyperbolic_radial(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.RADIAL_MODEL
    assert stats["curvature"] == M.CURVATURE
    assert stats["self_exclusion"] is True
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()
    assert np.all(np.linalg.norm(coords[valid], axis=1) > 0)


def test_hyperbolic_query_candidate_logits_backprop_to_candidates_and_scale():
    base = torch.randn(8, M.COORD_DIM)
    candidates = torch.randn(10, M.COORD_DIM, requires_grad=True)
    query_log_scale = torch.zeros(1, requires_grad=True)
    anchors = torch.tensor([0, 1, 2, 3])
    logits = M.hyperbolic_query_candidate_logits(
        base, anchors, candidates, query_log_scale
    )
    assert logits.shape == (4, 10)
    targets = torch.tensor([4, 5, 6, 7])
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    assert candidates.grad is not None and bool(torch.isfinite(candidates.grad).all())
    assert float(candidates.grad.abs().sum()) > 0
    assert query_log_scale.grad is not None and bool(torch.isfinite(query_log_scale.grad).all())
    assert float(query_log_scale.grad.abs().sum()) > 0


def test_hyperbolic_query_candidate_ranking_reduces_loss_and_exports_tangent_coords():
    rng = np.random.default_rng(23)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(n, dtype=np.int64)
    anchors = np.arange(n, dtype=np.int64)
    targets = (anchors + 1) % n
    coords, stats = M.train_hyperbolic_query_candidate(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == "lorentz_hyperboloid"
    assert stats["curvature"] == M.CURVATURE
    assert stats["query_scale"] > 0.0 and np.isfinite(stats["query_scale"])
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()


def test_hyperbolic_residual_ranking_reduces_loss_and_reports_geometry():
    rng = np.random.default_rng(17)
    n = 24
    base = rng.normal(size=(n, M.COORD_DIM)).astype(np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    valid = np.ones(n, dtype=bool)
    valid[0] = False
    catalog = np.arange(n, dtype=np.int64)
    anchors = np.arange(n, dtype=np.int64)
    targets = (anchors + 1) % n
    coords, stats = M.train_hyperbolic_residual(
        base, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["self_exclusion"] is True
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == "lorentz_hyperboloid"
    assert stats["curvature"] == M.CURVATURE
    assert coords.shape == (n, M.COORD_DIM)
    assert np.allclose(coords[~valid], 0.0)
    assert np.isfinite(coords[valid]).all()


def test_train_view_fusion_reduces_loss_and_reports_topk():
    rng = np.random.default_rng(11)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool), np.ones(n, dtype=bool),
             np.array([i % 4 != 0 for i in range(n)], dtype=bool)]
    catalog = np.arange(n, dtype=np.int64)
    anchors = np.arange(n, dtype=np.int64)
    targets = (anchors + 1) % n
    _, _, stats = M.train_view_fusion(
        views, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert stats["events"] == n
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert 0.0 <= stats["training_top1"] <= 1.0
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["view_normalize"] is True
    assert stats["fuse_normalize"] is True
    assert stats["candidate_weight_decay"] == M.CANDIDATE_WEIGHT_DECAY
    assert M.CANDIDATE_WEIGHT_DECAY > M.FUSION_WEIGHT_DECAY


def test_hyperbolic_view_fusion_logits_uses_lorentz_distance_and_self_masks():
    torch.manual_seed(73)
    anchor = torch.nn.functional.normalize(torch.randn(4, M.COORD_DIM), dim=-1)
    anchor.requires_grad_(True)
    candidate = torch.randn(10, M.COORD_DIM, requires_grad=True)
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    logits = M.hyperbolic_view_fusion_logits(anchor, candidate, anchor_ids, catalog)
    expected = -M.hyperbolic_distance_tangent_matrix(anchor, candidate)
    self_mask = catalog.unsqueeze(0) == anchor_ids.unsqueeze(1)
    expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-6, rtol=0.0)
    for row, anchor_item in enumerate(anchor_ids.tolist()):
        assert float(logits[row, anchor_item].detach()) <= -1.0e8
    assert not torch.allclose(
        logits.detach().float(), anchor.detach() @ candidate.detach().t(), atol=1e-4, rtol=0.0
    )
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert anchor.grad is not None and bool(torch.isfinite(anchor.grad).all())
    assert candidate.grad is not None and bool(torch.isfinite(candidate.grad).all())
    assert float(anchor.grad.abs().sum()) > 0
    assert float(candidate.grad.abs().sum()) > 0


def test_hyperbolic_view_fusion_training_reduces_loss_and_exports_unit_coords():
    rng = np.random.default_rng(79)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool), np.ones(n, dtype=bool),
             np.array([i % 4 != 0 for i in range(n)], dtype=bool)]
    catalog = np.arange(n, dtype=np.int64)
    anchors = np.arange(n, dtype=np.int64)
    targets = (anchors + 1) % n
    fusion, candidates, stats = M.train_hyperbolic_view_fusion(
        views, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.HYPERBOLIC_VIEW_FUSION_MODEL
    assert stats["self_exclusion"] is True
    assert stats["catalog"] == n
    assert candidates.weight.shape == (n, M.FUSION_DIM)
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert fused.shape == (n, M.FUSION_DIM)
    assert bool(item_valid.all())
    assert np.isfinite(fused.numpy()).all()
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)


def test_self_ranked_hyperbolic_view_fusion_logits_masks_self_and_backprops():
    torch.manual_seed(97)
    fused = torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    fused.requires_grad_(True)
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    logits = M.self_ranked_hyperbolic_view_fusion_logits(fused, anchor_ids, catalog)
    expected = -M.hyperbolic_distance_tangent_matrix(fused[anchor_ids], fused[catalog])
    self_mask = catalog.unsqueeze(0) == anchor_ids.unsqueeze(1)
    expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-6, rtol=0.0)
    for row, anchor_item in enumerate(anchor_ids.tolist()):
        assert float(logits[row, anchor_item].detach()) <= -1.0e8
    assert not torch.allclose(
        logits.detach().float(),
        fused.detach()[anchor_ids] @ fused.detach().t(),
        atol=1e-4, rtol=0.0,
    )
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert fused.grad is not None and bool(torch.isfinite(fused.grad).all())
    assert float(fused.grad.abs().sum()) > 0


def test_self_ranked_hyperbolic_view_fusion_training_reduces_loss_without_candidate_table():
    rng = np.random.default_rng(101)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool), np.ones(n, dtype=bool),
             np.array([i % 4 != 0 for i in range(n)], dtype=bool)]
    catalog = np.arange(n, dtype=np.int64)
    anchors = np.arange(n, dtype=np.int64)
    targets = (anchors + 1) % n
    fusion, stats = M.train_self_ranked_hyperbolic_view_fusion(
        views, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.SELF_RANKED_HYPERBOLIC_VIEW_FUSION_MODEL
    assert stats["self_exclusion"] is True
    assert stats["candidate_table"] is False
    assert stats["catalog"] == n
    assert stats["events"] == n
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)


def test_stop_gradient_prototype_hyperbolic_logits_detaches_prototypes_and_backprops_anchor():
    torch.manual_seed(109)
    fused = torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    fused.requires_grad_(True)
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    logits = M.stop_gradient_prototype_hyperbolic_logits(fused, anchor_ids, catalog)
    expected = -M.hyperbolic_distance_tangent_matrix(
        fused[anchor_ids], fused.detach()[catalog]
    )
    self_mask = catalog.unsqueeze(0) == anchor_ids.unsqueeze(1)
    expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-6, rtol=0.0)
    for row, anchor_item in enumerate(anchor_ids.tolist()):
        assert float(logits[row, anchor_item].detach()) <= -1.0e8
    loss = F.cross_entropy(logits, torch.tensor([4, 5, 6, 7]))
    loss.backward()
    assert fused.grad is not None and bool(torch.isfinite(fused.grad).all())
    assert float(fused.grad[anchor_ids].abs().sum()) > 0
    non_anchor = torch.tensor([4, 5, 6, 7, 8, 9])
    assert float(fused.grad[non_anchor].abs().sum()) == 0.0


def test_stop_gradient_prototype_hyperbolic_view_fusion_training_reduces_loss():
    rng = np.random.default_rng(113)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool), np.ones(n, dtype=bool),
             np.array([i % 4 != 0 for i in range(n)], dtype=bool)]
    catalog = np.arange(n, dtype=np.int64)
    anchors = np.arange(n, dtype=np.int64)
    targets = (anchors + 1) % n
    fusion, stats = M.train_stop_gradient_prototype_hyperbolic_view_fusion(
        views, valid, anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=8, lr=5e-2, weight_decay=0.0, seed=42, device="cpu",
    )
    assert np.isfinite(stats["final_loss"])
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["training_top10"] >= stats["training_top1"]
    assert stats["hyperbolic_model"] == M.STOP_GRADIENT_PROTOTYPE_FUSION_MODEL
    assert stats["self_exclusion"] is True
    assert stats["candidate_table"] is False
    assert stats["stop_gradient_prototypes"] is True
    assert stats["catalog"] == n
    assert stats["events"] == n
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)


def test_dual_prototype_hyperbolic_logits_combines_table_and_stopgrad_prototypes():
    torch.manual_seed(110)
    fused = torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    fused.requires_grad_(True)
    candidates = torch.nn.Parameter(
        torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    )
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    logits = M.dual_prototype_hyperbolic_logits(
        fused[anchor_ids], candidates, fused, anchor_ids, catalog,
        self_logit=M.NO_SELF_LOGIT,
    )
    table = M.hyperbolic_view_fusion_logits(
        fused[anchor_ids], candidates, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    proto = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    expected = 0.5 * (table + proto)
    assert torch.allclose(logits, expected, atol=1e-12, rtol=0.0)
    targets = torch.tensor([4, 5, 6, 7])
    loss = M.F.cross_entropy(logits, targets)
    loss.backward()
    assert float(fused.grad[anchor_ids].abs().sum()) > 0.0
    assert float(fused.grad[4:].abs().sum()) == 0.0
    assert float(candidates.grad.abs().sum()) > 0.0


def test_dual_prototype_hyperbolic_view_fusion_training_reduces_loss():
    rng = np.random.default_rng(111)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(n - 3, dtype=np.int64)
    targets = np.arange(3, n, dtype=np.int64)
    catalog = np.arange(n, dtype=np.int64)
    fusion, candidates, stats = M.train_dual_prototype_hyperbolic_view_fusion(
        views, valid,
        anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=12, lr=5e-3, weight_decay=0.0, seed=7, device="cpu",
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["hyperbolic_model"] == M.DUAL_PROTOTYPE_FUSION_MODEL
    assert stats["self_exclusion"] is True
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["prototype_weight"] == 0.5
    assert stats["catalog"] == n
    assert stats["events"] == n - 3
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)
    assert candidates.weight.shape == (n, M.FUSION_DIM)


def test_dual_geometry_hyperbolic_logits_combines_euclidean_table_and_lorentz_prototype():
    torch.manual_seed(112)
    fused = torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    fused.requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(10, M.COORD_DIM))
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    logits = M.dual_geometry_hyperbolic_logits(
        fused[anchor_ids], candidates, fused, anchor_ids, catalog,
        self_logit=M.NO_SELF_LOGIT,
    )
    table = M.euclidean_table_logits(
        fused[anchor_ids], candidates, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    proto = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    expected = 0.5 * (table + proto)
    assert torch.allclose(logits, expected, atol=1e-12, rtol=0.0)
    targets = torch.tensor([4, 5, 6, 7])
    loss = M.F.cross_entropy(logits, targets)
    loss.backward()
    assert float(fused.grad[anchor_ids].abs().sum()) > 0.0
    assert float(fused.grad[4:].abs().sum()) == 0.0
    assert float(candidates.grad.abs().sum()) > 0.0


def test_dual_geometry_hyperbolic_view_fusion_training_reduces_loss():
    rng = np.random.default_rng(113)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(n - 3, dtype=np.int64)
    targets = np.arange(3, n, dtype=np.int64)
    catalog = np.arange(n, dtype=np.int64)
    fusion, candidates, stats = M.train_dual_geometry_hyperbolic_view_fusion(
        views, valid,
        anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=12, lr=5e-3, weight_decay=0.0, seed=9, device="cpu",
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["hyperbolic_model"] == M.DUAL_GEOMETRY_FUSION_MODEL
    assert stats["self_exclusion"] is True
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["dual_geometry"] is True
    assert stats["prototype_weight"] == 0.5
    assert stats["catalog"] == n
    assert stats["events"] == n - 3
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)
    assert candidates.weight.shape == (n, M.FUSION_DIM)


def test_poe_dual_geometry_hyperbolic_logits_sums_euclidean_table_and_lorentz_prototype():
    torch.manual_seed(114)
    fused = torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    fused.requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(10, M.COORD_DIM))
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    logits = M.poe_dual_geometry_hyperbolic_logits(
        fused[anchor_ids], candidates, fused, anchor_ids, catalog,
        self_logit=M.NO_SELF_LOGIT,
    )
    table = M.euclidean_table_logits(
        fused[anchor_ids], candidates, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    proto = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    expected = table + proto
    assert torch.allclose(logits, expected, atol=1e-12, rtol=0.0)
    targets = torch.tensor([4, 5, 6, 7])
    loss = M.F.cross_entropy(logits, targets)
    loss.backward()
    assert float(fused.grad[anchor_ids].abs().sum()) > 0.0
    assert float(fused.grad[4:].abs().sum()) == 0.0
    assert float(candidates.grad.abs().sum()) > 0.0


def test_poe_dual_geometry_hyperbolic_view_fusion_training_reduces_loss():
    rng = np.random.default_rng(115)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(n - 3, dtype=np.int64)
    targets = np.arange(3, n, dtype=np.int64)
    catalog = np.arange(n, dtype=np.int64)
    fusion, candidates, stats = M.train_poe_dual_geometry_hyperbolic_view_fusion(
        views, valid,
        anchor_ids=anchors, target_ids=targets, catalog_ids=catalog,
        epochs=25, batch_size=12, lr=5e-3, weight_decay=0.0, seed=11, device="cpu",
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["hyperbolic_model"] == M.POE_DUAL_GEOMETRY_FUSION_MODEL
    assert stats["self_exclusion"] is True
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["poe_geometry"] is True
    assert stats["prototype_weight"] == 1.0
    assert stats["catalog"] == n
    assert stats["events"] == n - 3
    with torch.no_grad():
        views_t = [torch.as_tensor(v, dtype=torch.float32) for v in views]
        valid_t = [torch.as_tensor(v, dtype=torch.bool) for v in valid]
        fused, item_valid = fusion(views_t, valid_t)
    assert bool(item_valid.all())
    assert fused.shape == (n, M.FUSION_DIM)
    assert torch.allclose(fused.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0.0)
    assert candidates.weight.shape == (n, M.FUSION_DIM)


def test_v3_faithful_euclidean_logits_and_dual_loss_terms():
    torch.manual_seed(116)
    fused = torch.nn.functional.normalize(torch.randn(10, M.COORD_DIM), dim=-1)
    fused.requires_grad_(True)
    candidates = torch.nn.Parameter(torch.randn(10, M.COORD_DIM))
    anchor_ids = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(10)
    e_logits = M.v3_faithful_euclidean_logits(fused[anchor_ids], candidates)
    expected_e = fused[anchor_ids] @ candidates.T
    assert torch.allclose(e_logits, expected_e, atol=1e-12, rtol=0.0)
    p_logits = M.stop_gradient_prototype_hyperbolic_logits(
        fused, anchor_ids, catalog, self_logit=M.NO_SELF_LOGIT
    )
    targets = torch.tensor([4, 5, 6, 7])
    loss = M.F.cross_entropy(e_logits, targets) + M.F.cross_entropy(p_logits, targets)
    loss.backward()
    assert float(fused.grad[anchor_ids].abs().sum()) > 0.0
    assert float(fused.grad[4:].abs().sum()) == 0.0
    assert float(candidates.grad.abs().sum()) > 0.0


def test_attention_weighted_reverse_consensus_consistency_dual_geometry_training_reduces_loss():
    rng = np.random.default_rng(117)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    full_catalog = np.arange(n, dtype=np.int64)
    prototype_catalog = np.arange(20, dtype=np.int64)
    fusion, candidates, stats = M.train_symmetric_entropy_radial_hyperbolic_prototype_view_fusion(
        views, valid,
        anchor_ids=anchors, target_ids=targets,
        full_catalog_ids=full_catalog, prototype_catalog_ids=prototype_catalog,
        epochs=25, batch_size=8, lr=5e-3, weight_decay=0.0, seed=13, device="cpu",
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["hyperbolic_model"] == M.SYMMETRIC_ENTROPY_RADIAL_HYPERBOLIC_PROTOTYPE_MODEL
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["entropy_radial_prototypes"] is True
    assert stats["symmetric_entropy_radial_prototypes"] is True
    assert stats["prototype_radius_source"] == "normalized_attention_entropy"
    assert stats["prototype_radius_application"] == "anchors_and_prototypes"
    assert stats["prototype_radius_range"] == [1.0, 2.0]
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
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


def test_reverse_consensus_consistency_detaches_views_and_table_and_trains_fused_anchor_rows():
    torch.manual_seed(133)
    n = 12
    fused = torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
    view_dirs = [
        torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
        for _ in range(3)
    ]
    candidates = torch.nn.Parameter(torch.randn(n, M.COORD_DIM))
    attention = torch.full((n, 3), 1.0 / 3.0, dtype=fused.dtype)
    anchors = torch.tensor([0, 1, 2, 3])
    loss = M.attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused, view_dirs, attention, candidates, anchors
    )
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    loss.backward()
    for view_dir in view_dirs:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert candidates.grad is None or float(candidates.grad.abs().sum()) == 0.0
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0


def test_reverse_consensus_consistency_training_reduces_loss():
    rng = np.random.default_rng(134)
    n = 24
    views = [rng.normal(size=(n, M.VIEW_DIM)).astype(np.float32) for _ in range(3)]
    valid = [np.ones(n, dtype=bool) for _ in range(3)]
    valid[2] = np.zeros(n, dtype=bool)
    anchors = np.arange(16, 24, dtype=np.int64)
    targets = np.arange(8, 16, dtype=np.int64)
    fusion, candidates, stats = M.train_symmetric_entropy_radial_hyperbolic_prototype_view_fusion(
        views, valid,
        anchor_ids=anchors, target_ids=targets,
        full_catalog_ids=np.arange(n, dtype=np.int64),
        prototype_catalog_ids=np.arange(20, dtype=np.int64),
        epochs=25, batch_size=8, lr=5e-3, weight_decay=0.0, seed=31, device="cpu",
    )
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["hyperbolic_model"] == M.SYMMETRIC_ENTROPY_RADIAL_HYPERBOLIC_PROTOTYPE_MODEL
    assert stats["candidate_table"] is True
    assert stats["stop_gradient_prototypes"] is True
    assert stats["entropy_radial_prototypes"] is True
    assert stats["symmetric_entropy_radial_prototypes"] is True
    assert stats["prototype_radius_source"] == "normalized_attention_entropy"
    assert stats["prototype_radius_application"] == "anchors_and_prototypes"
    assert stats["prototype_radius_range"] == [1.0, 2.0]
    assert stats["reverse_consensus_consistency"] is True
    assert stats["reverse_consensus_consistency_weight"] == 1.0
    assert stats["reverse_consensus_consistency_space"] == "full_catalog_euclidean_logits"
    assert stats["reverse_consensus_consistency_teacher_aggregation"] == "attention_weighted_probability_mean"
    assert stats["attention_weighted_reverse_consensus_consistency_dual_geometry"] is True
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


def test_view_fusion_forward_with_views_returns_masked_attention():
    torch.manual_seed(141)
    n = 6
    views = [torch.randn(n, M.VIEW_DIM) for _ in range(3)]
    valid = [torch.ones(n, dtype=torch.bool) for _ in range(3)]
    for view_index in range(3):
        valid[view_index][0] = False
    valid[0][1] = False
    valid[1][1] = False
    fusion = M.ViewFusion()
    fused, has_any, view_directions, attention = fusion.forward_with_views(
        views, valid, return_attention=True
    )
    assert attention.shape == (n, 3)
    assert bool((~has_any[0]).item())
    assert torch.count_nonzero(attention[0]).item() == 0
    assert attention[1, 0].item() == 0.0
    assert attention[1, 1].item() == 0.0
    assert torch.isclose(attention[1, 2], torch.tensor(1.0), atol=1e-6, rtol=0.0)
    assert torch.allclose(attention[has_any].sum(dim=1), torch.ones(int(has_any.sum())), atol=1e-6, rtol=0.0)
    for view_index in range(3):
        assert torch.all(attention[~valid[view_index], view_index] == 0.0)
    fused_plain, has_any_plain, directions_plain = fusion.forward_with_views(views, valid)
    assert torch.allclose(fused, fused_plain)
    assert torch.equal(has_any, has_any_plain)
    assert all(torch.allclose(a, b) for a, b in zip(view_directions, directions_plain))


def test_attention_weighted_reverse_consensus_detaches_views_attention_and_table():
    torch.manual_seed(142)
    n = 12
    fused = torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
    view_dirs = [
        torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
        for _ in range(3)
    ]
    candidates = torch.nn.Parameter(torch.randn(n, M.COORD_DIM))
    attention_logits = torch.randn(n, 3, requires_grad=True)
    attention = torch.softmax(attention_logits, dim=1)
    anchors = torch.tensor([0, 1, 2, 3])
    loss = M.attention_weighted_reverse_consensus_euclidean_consistency_loss(
        fused, view_dirs, attention, candidates, anchors
    )
    with torch.no_grad():
        probe = candidates.detach()
        view_probs = torch.stack(
            [torch.softmax(view_dir[anchors] @ probe.T, dim=1) for view_dir in view_dirs], dim=1
        )
        weights = attention.detach()[anchors]
        teacher = (weights.unsqueeze(-1) * view_probs).sum(dim=1)
        student_log_probs = torch.log_softmax(fused[anchors] @ probe.T, dim=1)
        expected = (
            teacher * (torch.log(teacher.clamp_min(1e-12)) - student_log_probs)
        ).sum(dim=1).mean()
        uniform = view_probs.mean(dim=1)
        uniform_loss = (
            uniform * (torch.log(uniform.clamp_min(1e-12)) - student_log_probs)
        ).sum(dim=1).mean()
    assert loss.ndim == 0 and bool(torch.isfinite(loss))
    assert torch.allclose(loss, expected, atol=1e-12, rtol=0.0)
    assert not torch.allclose(loss, uniform_loss, atol=1e-8, rtol=0.0)
    loss.backward()
    for view_dir in view_dirs:
        assert view_dir.grad is None or float(view_dir.grad.abs().sum()) == 0.0
    assert candidates.grad is None or float(candidates.grad.abs().sum()) == 0.0
    assert attention_logits.grad is None
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0


def test_attention_entropy_radial_prototypes_radii_and_detachment():
    torch.manual_seed(147)
    n = 6
    fused = torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
    attention = torch.tensor(
        [
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.75, 0.25, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    valid_view_counts = torch.tensor([3, 3, 1, 2, 2, 0], dtype=torch.long)
    prototypes, radii = M.attention_entropy_radial_prototypes(fused, attention, valid_view_counts)
    entropy_75 = -(0.75 * np.log(0.75) + 0.25 * np.log(0.25)) / np.log(2.0)
    expected_radii = torch.tensor(
        [1.0, 2.0, 2.0, 1.0, 2.0 - entropy_75, 2.0], dtype=radii.dtype
    )
    assert prototypes.shape == fused.shape
    assert radii.shape == (n,)
    assert not prototypes.requires_grad
    assert not radii.requires_grad
    assert torch.allclose(radii, expected_radii, atol=1e-5, rtol=0.0)
    assert torch.allclose(
        prototypes, radii.unsqueeze(1) * fused.detach(), atol=1e-6, rtol=0.0
    )
    norms = prototypes.norm(dim=-1)
    assert torch.allclose(norms, expected_radii, atol=1e-5, rtol=0.0)
    assert float(radii.min()) >= 1.0 - 1e-6 and float(radii.max()) <= 2.0 + 1e-6


def test_entropy_radial_prototype_hyperbolic_logits_detach_and_differ_from_unit_prototypes():
    torch.manual_seed(148)
    n = 8
    fused = torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
    raw_attention = torch.randn(n, 3, requires_grad=True)
    valid_mask = torch.tensor(
        [
            [True, True, True],
            [True, True, True],
            [True, True, False],
            [True, True, True],
            [True, False, False],
            [True, True, True],
            [True, True, False],
            [True, False, False],
        ]
    )
    masked_logits = raw_attention.masked_fill(~valid_mask, float("-inf"))
    attention = torch.softmax(masked_logits, dim=1)
    valid_view_counts = valid_mask.sum(dim=1).to(torch.long)
    anchors = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(n, dtype=torch.long)
    logits = M.entropy_radial_stop_gradient_prototype_hyperbolic_logits(
        fused, attention, valid_view_counts, anchors, catalog
    )
    with torch.no_grad():
        probe_attn = attention.detach()
        probe_counts = valid_view_counts.detach()
        entropy = -(probe_attn * torch.log(probe_attn.clamp_min(1e-12))).sum(dim=1)
        h_norm = torch.where(
            probe_counts >= 2,
            entropy / torch.log(probe_counts.to(torch.float32).clamp_min(2.0)),
            torch.zeros_like(entropy),
        ).clamp(0.0, 1.0)
        radii = 2.0 - h_norm
        prototypes = radii.unsqueeze(1) * fused.detach()
        expected = -M.hyperbolic_distance_tangent_matrix(fused[anchors], prototypes)
        self_mask = anchors.unsqueeze(1) == catalog.unsqueeze(0)
        expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-5, rtol=0.0)
    assert torch.allclose(
        logits[self_mask], torch.full((4,), float(M.NO_SELF_LOGIT), dtype=logits.dtype)
    )
    unit_logits = M.stop_gradient_prototype_hyperbolic_logits(fused, anchors, catalog)
    assert not torch.allclose(logits, unit_logits, atol=1e-7, rtol=0.0)
    loss = logits.logsumexp(dim=1).mean()
    loss.backward()
    assert raw_attention.grad is None
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0


def test_symmetric_entropy_radial_prototype_hyperbolic_logits_uses_anchor_and_prototype_radii_and_detaches():
    torch.manual_seed(149)
    n = 8
    fused = torch.nn.functional.normalize(torch.randn(n, M.COORD_DIM), dim=-1).requires_grad_(True)
    raw_attention = torch.randn(n, 3, requires_grad=True)
    valid_mask = torch.tensor(
        [
            [True, True, True],
            [True, True, True],
            [True, True, False],
            [True, True, True],
            [True, False, False],
            [True, True, True],
            [True, True, False],
            [True, False, False],
        ]
    )
    masked_logits = raw_attention.masked_fill(~valid_mask, float("-inf"))
    attention = torch.softmax(masked_logits, dim=1)
    valid_view_counts = valid_mask.sum(dim=1).to(torch.long)
    anchors = torch.tensor([0, 1, 2, 3])
    catalog = torch.arange(n, dtype=torch.long)
    logits = M.symmetric_entropy_radial_prototype_hyperbolic_logits(
        fused, attention, valid_view_counts, anchors, catalog
    )
    with torch.no_grad():
        _, radii = M.attention_entropy_radial_prototypes(
            fused.detach(), attention.detach(), valid_view_counts.detach()
        )
        prototypes = radii.unsqueeze(1) * fused.detach()
        anchor_tangent = radii[anchors].unsqueeze(1) * fused[anchors]
        expected = -M.hyperbolic_distance_tangent_matrix(anchor_tangent, prototypes[catalog])
        self_mask = anchors.unsqueeze(1) == catalog.unsqueeze(0)
        expected = expected.masked_fill(self_mask, float(M.NO_SELF_LOGIT))
    assert torch.allclose(logits, expected, atol=1e-5, rtol=0.0)
    assert torch.allclose(
        logits[self_mask], torch.full((4,), float(M.NO_SELF_LOGIT), dtype=logits.dtype)
    )
    asymmetric = M.entropy_radial_stop_gradient_prototype_hyperbolic_logits(
        fused, attention, valid_view_counts, anchors, catalog
    )
    assert not torch.allclose(logits, asymmetric, atol=1e-7, rtol=0.0)
    logits.logsumexp(dim=1).mean().backward()
    assert raw_attention.grad is None
    assert fused.grad is not None
    assert float(fused.grad[anchors].abs().sum()) > 0.0
    non_anchor_mask = torch.ones(n, dtype=torch.bool)
    non_anchor_mask[anchors] = False
    assert float(fused.grad[non_anchor_mask].abs().sum()) == 0.0
