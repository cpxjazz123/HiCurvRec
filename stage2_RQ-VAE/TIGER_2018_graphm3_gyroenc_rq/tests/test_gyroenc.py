"""Issue #537: encoder-tail GyroLinear, cold parity, signs, SID-path consistency."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import gyroenc as GY  # noqa: E402
from model import RQVAE  # noqa: E402


def _config(in_dim=768, hidden=(512, 256, 128), codebook_dim=32):
    return SimpleNamespace(hidden_sizes=hidden, codebook_num=3,
                           codebook_size=(8, 8, 8), codebook_dim=codebook_dim,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _xavier(module):
    for item in module.modules():
        if isinstance(item, (nn.Linear, GY.GyroLinear)):
            nn.init.xavier_normal_(item.weight)
            if item.bias is not None:
                nn.init.zeros_(item.bias)


def _model(in_dim=64, hidden=(8, 16), seed=0):
    torch.manual_seed(seed)
    model = RQVAE(_config(in_dim=in_dim, hidden=hidden), in_dim=in_dim)
    _xavier(model)
    return model


def test_construction_matches_linear_rng_stream_and_cold_path():
    torch.manual_seed(5)
    reference = nn.Linear(128, 32)
    torch.manual_seed(5)
    tail = GY.GyroLinear(128, 32)
    assert torch.equal(tail.weight, reference.weight)
    assert torch.equal(tail.bias, reference.bias)
    h = torch.randn(24, 128)
    cold = tail(h, cold_curvature=True)
    exact = F.linear(h, tail.weight, tail.bias)
    assert torch.equal(cold, exact)
    with torch.no_grad():
        tail.tau.copy_(torch.tensor([0.3, 2.0, 0.05, 7.0]))
    warm = tail(h, torch.zeros(4), cold_curvature=False)
    assert torch.allclose(warm, exact, atol=1e-5, rtol=1e-6)
    grad_cold = torch.autograd.grad(cold.sum(), tail.weight, retain_graph=True)[0]
    grad_warm = torch.autograd.grad(warm.sum(), tail.weight, retain_graph=True)[0]
    assert torch.allclose(grad_cold, grad_warm, atol=1e-5, rtol=1e-6)


def test_encoder_prefix_is_bitwise_the_euclidean_hidden_state():
    model = _model(seed=1)
    x = torch.randn(16, 64)
    features = model.encoder.forward_features(x)
    cold = model.encoder(x, None, cold_curvature=True)
    assert torch.equal(cold, F.linear(features, model.encoder.tail.weight,
                                      model.encoder.tail.bias))
    encoded = model.encoder(x, torch.full((4,), 0.0), cold_curvature=False)
    assert torch.allclose(encoded, cold, atol=1e-5, rtol=1e-6)


def _fit_sign(target_curvature, seed, steps=400, lr=0.05):
    torch.manual_seed(seed)
    layer = GY.GyroLinear(128, 32)
    nn.init.xavier_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    h = torch.rand(16, 128)  # ReLU-like non-negative features
    with torch.no_grad():
        target = layer(h, torch.full((4,), target_curvature), cold_curvature=False)
    alpha = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    for _ in range(steps):
        c = GY.CMAX_DEFAULT * torch.tanh(alpha)
        loss = (layer(h, c, cold_curvature=False) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (GY.CMAX_DEFAULT * torch.tanh(alpha)).detach()


def test_sign_probe_on_nonnegative_features():
    wins = 0
    for seed in range(6):
        negative = _fit_sign(-0.3, seed)
        positive = _fit_sign(0.3, seed)
        if float(negative.mean()) < -0.15 and float(positive.mean()) > 0.15:
            wins += 1
    assert wins == 6, wins


def test_monotone_and_extreme_norms_are_finite():
    torch.manual_seed(2)
    z = torch.randn(1, 32, dtype=torch.float64)
    w = torch.randn(3, 32, dtype=torch.float64)
    w = w / w.norm(dim=-1, keepdim=True)
    grid = torch.linspace(-0.45, 0.45, 181, dtype=torch.float64)
    values = torch.stack([GY.signed_geodesic(z, w, c) for c in grid])
    diffs = values[1:] - values[:-1]
    mu = (z[0] @ w.t()) / (float(z.norm()) * w.norm(dim=-1))
    assert ((diffs * torch.sign(mu).unsqueeze(0)) <= 1e-12).all()
    for scale in (0.0, 100.0):
        big = torch.zeros(1, 32, dtype=torch.float64) if scale == 0 else z * scale
        big.requires_grad_(True)
        out = GY.signed_geodesic(big, w, torch.tensor(-0.4, dtype=torch.float64))
        out.sum().backward()
        assert bool(torch.isfinite(out).all()) and bool(torch.isfinite(big.grad).all())


def test_train_and_export_tokens_agree_and_differ_from_cold():
    model = _model(seed=3)
    x = torch.randn(64, 64)
    c = torch.tensor([0.35, -0.35, 0.2, -0.2])
    with torch.no_grad():
        model.encoder.tail.saved_curvatures.copy_(c)
        warm_tokens = model(x, curvatures=c, cold_curvature=False)[3]
        export = model.get_indices(x, curvatures=c, cold_curvature=False)
        cold_tokens = model.get_indices(x, cold_curvature=True)
        default_export = model.get_indices(x)
    assert torch.equal(warm_tokens, export)
    assert torch.equal(warm_tokens, default_export)
    assert not torch.equal(warm_tokens, cold_tokens)


def test_checkpoint_reload_reproduces_the_warm_export():
    model = _model(seed=6)
    x = torch.randn(48, 64)
    c = torch.tensor([0.3, -0.25, 0.15, -0.1])
    with torch.no_grad():
        model.encoder.tail.saved_curvatures.copy_(c)
        expected = model.get_indices(x)
    payload = {"state_dict": {name: value.detach().clone()
                              for name, value in model.state_dict().items()}}
    reloaded = _model(seed=7)
    reloaded.load_state_dict(payload["state_dict"], strict=False)
    with torch.no_grad():
        got = reloaded.get_indices(x)
    assert torch.equal(expected, got)


def test_tau_calibration_is_one_and_frozen():
    torch.manual_seed(4)
    features = torch.randn(256, 128) * torch.tensor(
        [0.3, 2.0, 0.05, 7.0]).repeat_interleave(32)
    tail = GY.GyroLinear(128, 32)
    tau = tail.calibrate_tau(features)
    parts = features.double().reshape(256, 4, 32)
    rms = parts.pow(2).sum(-1).mean(0).sqrt()
    assert torch.allclose(tau.double(), rms, atol=1e-6)
    normalized = parts / tau.double().reshape(1, 4, 1)
    assert torch.allclose(normalized.pow(2).sum(-1).mean(0).sqrt(),
                          torch.ones(4, dtype=torch.float64), atol=1e-6)
    before = tail.tau.clone()
    out = tail(features, torch.tensor([0.1, -0.2, 0.3, -0.4]), cold_curvature=False)
    out.square().mean().backward()
    assert torch.equal(tail.tau, before)


def test_joint_loss_reaches_encoder_tail_head_and_alpha():
    model = _model(seed=5)
    bank = GY.CurvBank()
    head = GC.build_readout(32, 32)
    x = torch.randn(32, 64)
    target = torch.randn(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    reconstructed, quant, _, _, quantized = model(
        x, curvatures=bank.curvatures(), cold_curvature=False, return_quantized=True)
    loss = (reconstructed.square().mean() + quant
            + GC.graph_coordinate_loss(head, quantized, target, valid))
    loss.backward()
    assert float(model.encoder.tail.weight.grad.abs().sum()) > 0.0
    assert float(model.encoder.tail.bias.grad.abs().sum()) > 0.0
    assert float(head.weight.grad.abs().sum()) > 0.0
    assert float(bank.alpha.grad.abs().sum()) > 0.0
