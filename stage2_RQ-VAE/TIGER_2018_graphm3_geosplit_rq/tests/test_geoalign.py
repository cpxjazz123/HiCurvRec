"""Issue #528: GeoAlignRQ readout geometry and wiring."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))

import geoalign as GA  # noqa: E402
import geoalign_reference as REF  # noqa: E402
import graphcoord as GC  # noqa: E402
from model import RQVAE  # noqa: E402


def _head(rows: int = 64, seed: int = 0) -> GA.GeoAlignHead:
    rng = np.random.default_rng(seed)
    coords = rng.standard_normal((rows, 32))
    valid = np.ones(rows, dtype=bool)
    return GA.GeoAlignHead(coords, valid)


def _config(dim=8, size=(8, 8, 8)):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=size,
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_reference_matches_the_vectorised_distance():
    rng = np.random.default_rng(1)
    for c in (-0.5, -0.05, 0.0, 0.05, 0.5):
        u = rng.standard_normal(32).astype(np.float64)
        v = rng.standard_normal(32).astype(np.float64)
        got = GA.geodesic_distance(
            torch.from_numpy(u).reshape(1, 32).float(),
            torch.from_numpy(v).reshape(1, 32).float(),
            torch.full((4,), c),
        )[0].double().numpy()
        want = np.asarray(REF.vector_distance(u.tolist(), v.tolist(), [c] * 4))
        assert np.allclose(got, want, rtol=1e-6, atol=1e-9), (c, got, want)


def test_zero_curvature_is_the_euclidean_distance():
    torch.manual_seed(2)
    u = torch.randn(16, 32, dtype=torch.float64)
    v = torch.randn(16, 32, dtype=torch.float64)
    got = GA.geodesic_distance(u, v, torch.zeros(4))
    block = (u - v).reshape(16, 4, 8).norm(dim=-1)
    assert torch.allclose(got, block, atol=1e-6)
    assert torch.allclose(block.pow(2).sum(-1), (u - v).pow(2).sum(-1), atol=1e-6)


def test_small_error_loss_is_the_elementwise_huber_loss():
    head = _head()
    head.alpha.data.zero_()
    prediction = torch.randn(24, 32) * 1e-4
    target = torch.zeros(24, 32)
    valid = torch.ones(24, dtype=torch.bool)
    got = GA.geo_alignment_loss(head, prediction, target, valid)
    want = F.huber_loss(prediction, target, delta=1.0)
    assert abs(float(got) - float(want)) < 1e-6


def test_metric_axioms_over_the_curvature_grid():
    torch.manual_seed(3)
    u = torch.randn(8, 32, dtype=torch.float64)
    v = torch.randn(8, 32, dtype=torch.float64)
    for c in (-0.5, -0.1, -1e-6, 0.0, 1e-6, 0.1, 0.5):
        cc = torch.full((4,), c)
        d = GA.geodesic_distance(u, v, cc)
        assert bool(torch.isfinite(d).all()) and bool((d >= 0).all())
        assert bool((GA.geodesic_distance(u, u, cc) < 1e-6).all())
        assert torch.allclose(d, GA.geodesic_distance(v, u, cc), atol=1e-9)


def test_c1_derivative_at_zero_is_minus_w2_over_three():
    torch.manual_seed(4)
    u = torch.randn(1, 32, dtype=torch.float64)
    v = torch.randn(1, 32, dtype=torch.float64)
    uu = u.reshape(1, 4, 8)
    vv = v.reshape(1, 4, 8)
    w2 = (uu.pow(2).sum(-1) * vv.pow(2).sum(-1) - (uu * vv).sum(-1).pow(2)).mean()
    eps = 1e-9
    plus = GA.geodesic_distance(u, v, torch.full((4,), eps, dtype=torch.float64)).pow(2)
    minus = GA.geodesic_distance(u, v, torch.full((4,), -eps, dtype=torch.float64)).pow(2)
    derivative = float(((plus - minus) / (2 * eps)).mean())
    assert abs(derivative - (-float(w2) / 3.0)) <= max(1e-4 * abs(float(w2)), 1e-6)


def test_extreme_radius_is_finite_in_forward_and_backward_for_both_signs():
    torch.manual_seed(5)
    u = torch.randn(2, 32, dtype=torch.float64) * 1e6
    v = torch.randn(2, 32, dtype=torch.float64) * 1e6
    u.requires_grad_(True)
    v.requires_grad_(True)
    alpha = torch.tensor([0.9, -0.9, 1e-4, -1e-4], dtype=torch.float32, requires_grad=True)
    d = GA.geodesic_distance(u, v, GA.curvatures(alpha))
    assert bool(torch.isfinite(d).all())
    d.sum().backward()
    assert bool(torch.isfinite(u.grad).all()) and bool(torch.isfinite(v.grad).all())
    assert bool(torch.isfinite(alpha.grad).all())


def test_diameter_normalisation_is_one_and_blocks_sphere_shrink():
    head = _head()
    ratio, diameter = head.diameter_ratio()
    assert torch.allclose(ratio, torch.ones(4, dtype=ratio.dtype), atol=1e-5)
    d0 = head.ref_d0.to(torch.float64)
    assert torch.allclose(ratio * diameter, d0.to(ratio.dtype), atol=1e-5)
    before = GA.geodesic_distance(head.ref_u.reshape(-1, 32), head.ref_v.reshape(-1, 32),
                                  torch.zeros(4)).pow(2).mean(dim=0).sqrt()
    assert torch.allclose(head.ref_d0.to(torch.float64), before.to(torch.float64), atol=1e-6)
    # A diameter-normalisation mutation (ratio dropped) changes this RMS for c != 0.
    with torch.no_grad():
        head.alpha.fill_(float(torch.atanh(torch.tensor(0.4 / GA.C_MAX))))
    norm = head.normalized_distance(head.ref_u.reshape(-1, 32), head.ref_v.reshape(-1, 32))
    rms = norm.to(torch.float64).pow(2).mean(dim=0).sqrt()
    assert torch.allclose(rms, head.ref_d0.to(torch.float64), atol=1e-4)


def test_curvature_moves_distance_in_the_expected_direction():
    torch.manual_seed(6)
    u = torch.randn(8, 32, dtype=torch.float64)
    v = torch.randn(8, 32, dtype=torch.float64)
    euclid = GA.geodesic_distance(u, v, torch.zeros(4))
    hyper = GA.geodesic_distance(u, v, torch.full((4,), -0.4))
    sphere = GA.geodesic_distance(u, v, torch.full((4,), 0.4))
    assert bool((hyper > euclid.expand_as(hyper)).all())
    assert bool((sphere < euclid.expand_as(sphere)).all())


def test_return_parts_is_bit_identical_to_the_default_path():
    torch.manual_seed(7)
    raw = RQVAE(_config(dim=32), in_dim=32)
    x = torch.randn(12, 32)
    a = raw(x, return_quantized=True)
    b = raw(x, return_parts=True)
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert a[2] == b[2]
    assert torch.equal(a[3], b[3])
    assert torch.equal(a[4], b[4])
    assert b[5] is not None and b[6] is not None
    assert torch.equal(b[6], raw.encoder(x))
    # prefix = q1 + q2 is the cumulative first two layers
    emb = raw.rq.vq_layers[0].embed_code(b[3][:, 0]) + raw.rq.vq_layers[1].embed_code(b[3][:, 1])
    assert torch.allclose(b[5], emb, atol=1e-6)


def test_warm_loss_reaches_every_parameter_group():
    torch.manual_seed(8)
    raw = RQVAE(_config(dim=32), in_dim=32)
    head = _head()
    x = torch.randn(12, 32)
    reconstructed, quant, _, tokens, _, prefix, encoded = raw(x, return_parts=True)
    loss = F.mse_loss(reconstructed, x) + quant
    target = torch.randn(12, 32)
    valid = torch.ones(12, dtype=torch.bool)
    aux = (GA.geo_alignment_loss(head, prefix, target, valid)
           + 0.5 * GA.leaf_dispersion_loss(encoded - prefix.detach(), tokens))
    (loss + aux).backward()
    for name, parameter in list(raw.named_parameters()) + list(head.named_parameters()):
        assert parameter.grad is not None, name
        assert bool(torch.isfinite(parameter.grad).all()), name
    assert head.alpha.grad is not None and float(head.alpha.grad.abs().sum()) > 0


def test_curvatures_stay_bounded_and_zero_at_initialisation():
    alpha = torch.zeros(4)
    assert torch.all(GA.curvatures(alpha) == 0)
    assert torch.all(GA.curvatures(torch.tensor([1e6, -1e6, 0.0, 1.0])).abs() <= GA.C_MAX)


def test_prefix_branch_reaches_the_low_codebooks():
    torch.manual_seed(9)
    raw = RQVAE(_config(dim=32), in_dim=32)
    head = _head()
    x = torch.randn(10, 32)
    reconstructed, quant, _, _, _, prefix, _ = raw(x, return_parts=True)
    target = torch.randn(10, 32)
    valid = torch.ones(10, dtype=torch.bool)
    aux = GA.geo_alignment_loss(head, prefix, target, valid)
    # The frozen STE detaches the codebook from the readout path, so the joint
    # training loss (quant + readout) is what must reach the low codebooks.
    (quant + aux).backward()
    for layer in raw.rq.vq_layers[:2]:
        grads = [p.grad for p in layer.parameters() if p.grad is not None]
        assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
        assert any(float(g.abs().sum()) > 0 for g in grads)
    encoder_grads = [p.grad for p in raw.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)


def test_sign_probe_learns_both_curvature_signs():
    """Angular and radial error families must end on opposite curvature signs."""
    rng = np.random.default_rng(5)
    n = 128
    tgt = rng.standard_normal((n, 32))
    valid = torch.ones(n, dtype=torch.bool)
    head = GA.GeoAlignHead(tgt, np.ones(n, dtype=bool), pairs=128)
    with torch.no_grad():
        head.head.weight.copy_(torch.eye(32))
        head.head.bias.zero_()
    t = torch.tensor(tgt, dtype=torch.float32)

    def rotated(x, theta=0.3):
        out = x.clone()
        for k in range(GA.PARTS):
            a = x[:, k * 8].clone()
            b = x[:, k * 8 + 1].clone()
            out[:, k * 8] = a * math.cos(theta) - b * math.sin(theta)
            out[:, k * 8 + 1] = a * math.sin(theta) + b * math.cos(theta)
        return out

    signs = {}
    for name, prediction in (("angular", rotated(t)), ("radial", t * 0.55)):
        head.alpha.data.zero_()
        optimizer = torch.optim.Adam([head.alpha], lr=0.1)
        for _ in range(80):
            optimizer.zero_grad()
            loss = GA.geo_alignment_loss(head, prediction, t, valid)
            loss.backward()
            optimizer.step()
        signs[name] = GA.curvatures(head.alpha).detach()
    assert bool((signs["angular"] > 0.3).all())
    assert bool((signs["radial"] < -0.3).all())


def _raw_with_parts(seed=11):
    torch.manual_seed(seed)
    raw = RQVAE(_config(dim=32), in_dim=32)
    x = torch.randn(8, 32)
    return raw, x


def test_leaf_dispersion_gradient_only_reaches_the_encoder():
    raw, x = _raw_with_parts()
    head = _head()
    _, _, _, tokens, _, prefix, encoded = raw(x, return_parts=True)
    loss = GA.leaf_dispersion_loss(encoded - prefix.detach(), tokens)
    loss.backward()
    encoder_grads = [p.grad for p in raw.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)
    for index in (0, 1):
        assert all(p.grad is None for p in raw.rq.vq_layers[index].parameters())
    assert all(p.grad is None for p in head.parameters())
    # The wrong construction (quantized - prefix) has exactly zero gradient on
    # the encoder and on every codebook: nothing can learn from it.
    for parameter in raw.parameters():
        parameter.grad = None
    _, _, _, _, quantized, prefix2, _ = raw(x, return_parts=True)
    zero = GA.leaf_dispersion_loss(quantized - prefix2, tokens)
    zero.backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) == 0.0
               for p in raw.encoder.parameters())
    assert all(p.grad is None for p in raw.rq.vq_layers[0].parameters())


def test_leaf_dispersion_bucket_selection_and_scale_invariance():
    leaf = torch.zeros(4, 32, dtype=torch.float64)
    leaf[0, 0] = 1.0
    leaf[1, 0] = 2.0          # same prefix as 0, aligned -> one pair
    leaf[2, 0] = -1.0         # different prefix, opposite
    leaf[3, 0] = 0.0
    tokens = torch.tensor([[1, 2, 0], [1, 2, 1], [3, 4, 0], [5, 6, 0]])
    mask = GA.same_prefix_mask(tokens)
    assert int(mask.sum()) == 1 and bool(mask[0, 1])
    assert float(GA.leaf_dispersion_loss(leaf, tokens)) == pytest.approx(1.0)
    # Scale-free: scaling a leaf by 10 does not change the loss.
    scaled = leaf.clone()
    scaled[0] *= 10.0
    scaled[1] *= 10.0
    assert float(GA.leaf_dispersion_loss(scaled, tokens)) == pytest.approx(1.0)
    # No pairs -> exactly zero.
    empty = torch.tensor([[1, 2, 0], [3, 4, 0], [5, 6, 0]])
    assert float(GA.leaf_dispersion_loss(leaf[:3], empty)) == 0.0
    # Orthogonal pair -> zero.
    orth = torch.zeros(2, 32, dtype=torch.float64)
    orth[0, 0] = 1.0
    orth[1, 1] = 1.0
    assert float(GA.leaf_dispersion_loss(orth, torch.tensor([[1, 2, 0], [1, 2, 1]]))) == 0.0


def test_leaf_dispersion_is_tangential():
    torch.manual_seed(12)
    leaf = torch.randn(2, 32, dtype=torch.float64, requires_grad=True)
    tokens = torch.tensor([[1, 2, 0], [1, 2, 1]])
    loss = GA.leaf_dispersion_loss(leaf, tokens)
    loss.backward()
    radial = (leaf.grad * leaf).sum(dim=-1)
    assert torch.allclose(radial, torch.zeros_like(radial), atol=1e-9)


def test_motif_supervision_is_prefix_only():
    source = (TREE / "train_rqvae.py").read_text()
    assert "geo_alignment_loss(\n                    geohead, prefix" in source
    assert "geo_alignment_loss(\n                    geohead, quantized" not in source
    assert "LEAF_DISP_WEIGHT         = 0.5" in source
