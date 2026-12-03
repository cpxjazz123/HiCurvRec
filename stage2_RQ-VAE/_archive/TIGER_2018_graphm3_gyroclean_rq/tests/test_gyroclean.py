"""Issue #534: Gyro-Linear readout, frozen tau, cold equivalence, sign probes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import gyroclean as GY  # noqa: E402
import gyroclean_reference as REF  # noqa: E402


def _head(seed=0, in_features=32, out_features=16):
    torch.manual_seed(seed)
    head = GY.GyroLinear(in_features, out_features)
    nn.init.xavier_normal_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def test_cold_is_exactly_linear_and_zero_curvature_matches():
    head = _head(1)
    z = torch.randn(12, 32)
    cold = head(z, cold_curvature=True)
    exact = F.linear(z, head.weight, head.bias)
    assert torch.equal(cold, exact)
    with torch.no_grad():
        head.tau.copy_(torch.tensor([0.31, 2.7, 0.05, 9.0]))
    zeros = torch.zeros(4)
    warm = head(z, zeros, cold_curvature=False)
    assert torch.allclose(warm, exact, atol=1e-5, rtol=1e-6)
    grad_cold = torch.autograd.grad(cold.sum(), head.weight, retain_graph=True)[0]
    grad_warm = torch.autograd.grad(warm.sum(), head.weight, retain_graph=True)[0]
    assert torch.allclose(grad_cold, grad_warm, atol=1e-5, rtol=1e-6)


def test_cold_start_does_not_touch_alpha():
    head = _head(2)
    bank = GY.CurvBank()
    z = torch.randn(8, 32)
    target = torch.randn(8, 16)
    valid = torch.ones(8, dtype=torch.bool)
    loss = GY.gyro_graph_loss(head, z, target, valid, bank.zero(), cold_curvature=True)
    loss.backward()
    assert bank.alpha.grad is None or float(bank.alpha.grad.abs().sum()) == 0.0
    assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0.0


def test_distance_is_strictly_monotone_and_finite():
    torch.manual_seed(3)
    z = torch.randn(1, 8, dtype=torch.float64)
    w = torch.randn(3, 8, dtype=torch.float64)
    w = w / w.norm(dim=-1, keepdim=True)
    grid = torch.linspace(-0.45, 0.45, 181, dtype=torch.float64)
    values = torch.stack([GY.signed_geodesic(z, w, c) for c in grid])
    diffs = values[1:] - values[:-1]
    mu = (z[0] @ w.t()) / (float(z.norm()) * w.norm(dim=-1))
    signed = diffs * torch.sign(mu).unsqueeze(0)
    assert (signed <= 1e-12).all(), float(signed.max())
    z_big = torch.randn(1, 8, dtype=torch.float64)
    z_big = z_big * (30.0 / float(z_big.norm()))
    values = torch.stack([GY.signed_geodesic(z_big, w, c) for c in grid])
    diffs = values[1:] - values[:-1]
    mu = (z_big[0] @ w.t()) / (float(z_big.norm()) * w.norm(dim=-1))
    signed = diffs * torch.sign(mu).unsqueeze(0)
    assert (signed <= 1e-12).all(), float(signed.max())
    for c in (-0.45, -1e-5, 0.0, 1e-5, 0.45):
        assert bool(torch.isfinite(GY.signed_geodesic(z_big, w, torch.tensor(c))).all())


def test_extreme_radius_forward_and_backward_are_finite():
    torch.manual_seed(4)
    z = torch.randn(6, 32, dtype=torch.float64)
    z[0] = z[0] * (100.0 / z[0].norm())
    z[1] = 0.0
    z.requires_grad_(True)
    head = _head(4)
    head.double()
    head.weight.requires_grad_(True)
    bank = GY.CurvBank()
    out = head(z, bank.curvatures().double(), cold_curvature=False)
    out.square().mean().backward()
    assert bool(torch.isfinite(out).all())
    assert bool(torch.isfinite(z.grad).all())
    assert bool(torch.isfinite(head.weight.grad).all())


def _fit_curvature(target_curvature, seed, steps=400, lr=0.05):
    torch.manual_seed(seed)
    weight = torch.randn(12, 32)
    bias = torch.zeros(12)
    z = torch.randn(16, 32)
    layer = GY.GyroLinear(32, 12)
    with torch.no_grad():
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
        target = layer(z, torch.full((4,), target_curvature), cold_curvature=False)
    alpha = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    for _ in range(steps):
        c = GY.CMAX_DEFAULT * torch.tanh(alpha)
        loss = (layer(z, c, cold_curvature=False) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (GY.CMAX_DEFAULT * torch.tanh(alpha)).detach()


def test_sign_recovery_is_20_of_20():
    wins = 0
    for seed in range(20):
        negative = _fit_curvature(-0.3, seed)
        positive = _fit_curvature(0.3, seed)
        if float(negative.mean()) < -0.15 and float(positive.mean()) > 0.15:
            wins += 1
    assert wins == 20, wins


def test_tau_calibration_sets_rms_one_and_freezes():
    torch.manual_seed(5)
    z = torch.randn(256, 32) * torch.tensor([0.3, 2.0, 0.05, 7.0]).repeat_interleave(8)
    head = _head(5)
    tau = head.calibrate_tau(z)
    parts = z.double().reshape(256, 4, 8)
    rms = parts.pow(2).sum(-1).mean(0).sqrt()
    assert torch.allclose(tau.double(), rms, atol=1e-6)
    normalized = parts / tau.double().reshape(1, 4, 1)
    assert torch.allclose(normalized.pow(2).sum(-1).mean(0).sqrt(),
                          torch.ones(4, dtype=torch.float64), atol=1e-6)
    before = head.tau.clone()
    out = head(z, torch.tensor([0.1, -0.2, 0.3, -0.4]), cold_curvature=False)
    out.square().mean().backward()
    assert torch.equal(head.tau, before)


def test_gyro_loss_reaches_head_bias_and_alpha():
    head = _head(6)
    bank = GY.CurvBank()
    z = torch.randn(16, 32)
    target = torch.randn(16, 16)
    valid = torch.ones(16, dtype=torch.bool)
    loss = GY.gyro_graph_loss(head, z, target, valid, bank.curvatures(),
                              cold_curvature=False)
    loss.backward()
    assert float(head.weight.grad.abs().sum()) > 0.0
    assert float(head.bias.grad.abs().sum()) > 0.0
    assert bank.alpha.grad is not None and float(bank.alpha.grad.abs().sum()) > 0.0


def test_reference_matches_the_vectorised_distance():
    rng = np.random.default_rng(7)
    for c in (-0.4, -0.01, 0.0, 0.01, 0.4):
        z = rng.standard_normal(8)
        w = rng.standard_normal(8)
        w = w / np.linalg.norm(w)
        got = float(GY.signed_geodesic(torch.from_numpy(z).reshape(1, 8).double(),
                                       torch.from_numpy(w).reshape(1, 8).double(),
                                       torch.tensor(c, dtype=torch.float64))[0])
        want = REF.signed_geodesic(z, w, c)
        assert abs(got - want) < 1e-6
