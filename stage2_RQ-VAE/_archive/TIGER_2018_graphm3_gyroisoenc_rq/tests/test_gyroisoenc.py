"""Issue #538: energy-preserving iso-normalised curvature encoder tail."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import gyroisoenc as GY  # noqa: E402
from model import RQVAE  # noqa: E402


def _config(in_dim=768, hidden=(512, 256, 128), codebook_dim=32):
    return SimpleNamespace(hidden_sizes=hidden, codebook_num=3,
                           codebook_size=(8, 8, 8), codebook_dim=codebook_dim,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _xavier(module):
    for item in module.modules():
        if isinstance(item, (nn.Linear, GY.GyroIsoLinear)):
            nn.init.xavier_normal_(item.weight)
            if item.bias is not None:
                nn.init.zeros_(item.bias)


def _model(in_dim=64, hidden=(8, 16), seed=0):
    torch.manual_seed(seed)
    model = RQVAE(_config(in_dim=in_dim, hidden=hidden), in_dim=in_dim)
    _xavier(model)
    return model


def _tail(seed=0):
    torch.manual_seed(seed)
    tail = GY.GyroIsoLinear(128, 32)
    nn.init.xavier_normal_(tail.weight)
    nn.init.zeros_(tail.bias)
    return tail


def test_energy_is_conserved_and_radius_is_bounded():
    tail = _tail(1)
    h = torch.randn(16, 128) * 3.0
    c = torch.linspace(-0.45, 0.45, 4)
    z = tail(h, c, cold_curvature=False)
    u_euc = tail.euclidean_output(h)
    lhs = (z - tail.bias).norm(dim=-1)
    rhs = u_euc.norm(dim=-1)
    assert torch.allclose(lhs, rhs, atol=1e-5, rtol=1e-5), (lhs, rhs)
    scale = GY.per_sample_rms(h)
    blocks = (h / scale.unsqueeze(-1)).reshape(16, 4, 32)
    rms = torch.sqrt(blocks.pow(2).sum(-1).mean(-1))
    assert torch.allclose(rms, torch.ones(16), atol=1e-6)
    assert float(GY.safe_norm(blocks).max()) <= 2.0 + 1e-6
    extreme = torch.randn(4, 128)
    extreme = extreme * (1e4 / extreme.norm(dim=-1, keepdim=True))
    extreme.requires_grad_(True)
    out = tail(extreme, c, cold_curvature=False)
    out.square().mean().backward()
    assert bool(torch.isfinite(out).all()) and bool(torch.isfinite(extreme.grad).all())
    zeros = torch.zeros(2, 128)
    assert bool(torch.isfinite(tail(zeros, c, cold_curvature=False)).all())


def test_cold_and_zero_curvature_are_the_exact_linear_path():
    torch.manual_seed(5)
    reference = nn.Linear(128, 32)
    torch.manual_seed(5)
    tail = GY.GyroIsoLinear(128, 32)
    assert torch.equal(tail.weight, reference.weight)
    assert torch.equal(tail.bias, reference.bias)
    h = torch.randn(24, 128)
    exact = F.linear(h, tail.weight, tail.bias)
    assert torch.equal(tail(h, cold_curvature=True), exact)
    assert torch.allclose(tail(h, torch.zeros(4), cold_curvature=False), exact,
                          atol=1e-5, rtol=1e-6)
    grad_cold = torch.autograd.grad(tail(h, cold_curvature=True).sum(),
                                    tail.weight, retain_graph=True)[0]
    grad_zero = torch.autograd.grad(tail(h, torch.zeros(4), cold_curvature=False).sum(),
                                    tail.weight, retain_graph=True)[0]
    assert torch.allclose(grad_cold, grad_zero, atol=1e-5, rtol=1e-6)


def _fit_sign(target_curvature, seed, steps=400, lr=0.05):
    torch.manual_seed(seed)
    layer = GY.GyroIsoLinear(128, 32)
    nn.init.xavier_normal_(layer.weight)
    nn.init.zeros_(layer.bias)
    h = torch.rand(16, 128)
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


def test_sign_probe_and_nonzero_direction():
    wins = 0
    for seed in range(6):
        negative = _fit_sign(-0.3, seed)
        positive = _fit_sign(0.3, seed)
        if float(negative.mean()) < -0.15 and float(positive.mean()) > 0.15:
            wins += 1
    assert wins == 6, wins
    tail = _tail(3)
    h = torch.rand(8, 128)
    u_euc = tail.euclidean_output(h)
    z = tail(h, torch.tensor([0.45, -0.45, 0.45, -0.45]), cold_curvature=False) - tail.bias
    cosine = (z * u_euc).sum(-1) / (z.norm(dim=-1) * u_euc.norm(dim=-1))
    assert float(cosine.abs().min()) < 0.999


def test_single_row_and_batch_agree_and_export_matches_training():
    model = _model(seed=2)
    x = torch.randn(64, 64)
    c = torch.tensor([0.35, -0.35, 0.2, -0.2])
    with torch.no_grad():
        model.encoder.tail.saved_curvatures.copy_(c)
        batch_z = model.encoder(x, c, cold_curvature=False)
        rows_z = torch.cat([model.encoder(x[i:i + 1], c, cold_curvature=False)
                            for i in range(x.shape[0])])
        batch_tokens = model(x, curvatures=c, cold_curvature=False)[3]
        default_export = model.get_indices(x)
    assert torch.allclose(batch_z, rows_z, atol=1e-5, rtol=1e-6)
    assert torch.equal(batch_tokens, default_export)
    with torch.no_grad():
        cold_tokens = model.get_indices(x, cold_curvature=True)
    assert not torch.equal(batch_tokens, cold_tokens)


def test_checkpoint_reload_reproduces_the_warm_export():
    model = _model(seed=4)
    x = torch.randn(48, 64)
    c = torch.tensor([0.3, -0.25, 0.15, -0.1])
    with torch.no_grad():
        model.encoder.tail.saved_curvatures.copy_(c)
        expected = model.get_indices(x)
    payload = {name: value.detach().clone() for name, value in model.state_dict().items()}
    reloaded = _model(seed=9)
    reloaded.load_state_dict(payload, strict=False)
    with torch.no_grad():
        got = reloaded.get_indices(x)
    assert torch.equal(expected, got)


def test_joint_loss_reaches_encoder_tail_head_and_alpha():
    model = _model(seed=5)
    bank = GY.CurvBank()
    with torch.no_grad():
        bank.alpha.fill_(0.5)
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
