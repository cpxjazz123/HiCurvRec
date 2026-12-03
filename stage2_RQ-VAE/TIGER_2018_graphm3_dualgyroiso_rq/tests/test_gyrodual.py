"""Issue #539: dual-end energy-preserving curvature autoencoder."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

torch.set_num_threads(1)
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import gyrodual as GY  # noqa: E402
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


def _tail(in_dim, out_dim, seed=0):
    torch.manual_seed(seed)
    tail = GY.GyroIsoLinear(in_dim, out_dim)
    nn.init.xavier_normal_(tail.weight)
    nn.init.zeros_(tail.bias)
    return tail


def test_both_ends_conserve_energy_and_bound_the_radius():
    enc = _tail(128, 32, seed=1)
    dec = _tail(32, 128, seed=2)
    h = torch.randn(16, 128) * 3.0
    c_enc = torch.linspace(-0.45, 0.45, 4)
    c_dec = torch.linspace(0.45, -0.45, 4)
    y = enc(h, c_enc, cold_curvature=False)
    z = dec(y, c_dec, cold_curvature=False)
    for layer, x, c in ((enc, h, c_enc), (dec, y, c_dec)):
        lhs = (layer(x, c, cold_curvature=False) - layer.bias).norm(dim=-1)
        rhs = layer.euclidean_output(x).norm(dim=-1)
        assert torch.allclose(lhs, rhs, atol=1e-5, rtol=1e-5), (lhs, rhs)
        scale = GY.per_sample_rms(x, layer.parts)
        blocks = (x / scale.unsqueeze(-1)).reshape(x.shape[0], 4, layer.sub_dim)
        rms = torch.sqrt(blocks.pow(2).sum(-1).mean(-1))
        assert torch.allclose(rms, torch.ones(x.shape[0]), atol=1e-6)
        assert float(GY.safe_norm(blocks).max()) <= 2.0 + 1e-6
    extreme = torch.randn(4, 128)
    extreme = extreme * (1e4 / extreme.norm(dim=-1, keepdim=True))
    extreme.requires_grad_(True)
    out = dec(enc(extreme, c_enc, cold_curvature=False), c_dec, cold_curvature=False)
    out.square().mean().backward()
    assert bool(torch.isfinite(out).all()) and bool(torch.isfinite(extreme.grad).all())


def test_cold_and_zero_curvature_are_exact_linear_projections():
    torch.manual_seed(7)
    ref_enc = nn.Linear(128, 32)
    torch.manual_seed(7)
    enc = GY.GyroIsoLinear(128, 32)
    assert torch.equal(enc.weight, ref_enc.weight) and torch.equal(enc.bias, ref_enc.bias)
    h = torch.randn(24, 128)
    exact = F.linear(h, enc.weight, enc.bias)
    assert torch.equal(enc(h, cold_curvature=True), exact)
    assert torch.allclose(enc(h, torch.zeros(4), cold_curvature=False), exact,
                          atol=1e-5, rtol=1e-6)
    model = _model(seed=2)
    x = torch.randn(8, 64)
    with torch.no_grad():
        cold = model(x, cold_curvature=True)
        zero = model(x, curvatures=torch.zeros(4),
                     decoder_curvatures=torch.zeros(4), cold_curvature=False)
        cold_z = model.encoder(x, cold_curvature=True)
        zero_z = model.encoder(x, torch.zeros(4), cold_curvature=False)
    assert torch.allclose(cold[0], zero[0], atol=1e-5, rtol=1e-6)
    assert torch.allclose(cold_z, zero_z, atol=1e-5, rtol=1e-6)


def _fit_sign(tail, target_curvature, seed, steps=250, lr=0.05):
    torch.manual_seed(seed)
    nn.init.xavier_normal_(tail.weight)
    nn.init.zeros_(tail.bias)
    x = torch.rand(16, tail.in_features)
    with torch.no_grad():
        target = tail(x, torch.full((4,), target_curvature), cold_curvature=False)
    alpha = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=lr)
    for _ in range(steps):
        c = GY.CMAX_DEFAULT * torch.tanh(alpha)
        loss = (tail(x, c, cold_curvature=False) - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (GY.CMAX_DEFAULT * torch.tanh(alpha)).detach()


def test_both_ends_learn_independent_signed_curvature():
    for seed in range(2):
        enc_neg = _fit_sign(_tail(128, 32, seed), -0.3, seed)
        enc_pos = _fit_sign(_tail(128, 32, seed), 0.3, seed)
        assert float(enc_neg.mean()) < -0.15 and float(enc_pos.mean()) > 0.15
    for seed in range(2):
        dec_neg = _fit_sign(_tail(32, 128, seed), -0.3, seed)
        dec_pos = _fit_sign(_tail(32, 128, seed), 0.3, seed)
        assert float(dec_neg.mean()) < -0.15 and float(dec_pos.mean()) > 0.15


def test_dual_end_to_end_curvatures_do_not_collapse():
    torch.manual_seed(11)
    enc = _tail(128, 32, seed=11)
    dec = _tail(32, 128, seed=12)
    x = torch.randn(64, 128)
    alpha_enc = torch.zeros(4, requires_grad=True)
    alpha_dec = torch.zeros(4, requires_grad=True)
    opt = torch.optim.Adam([alpha_enc, alpha_dec], lr=0.05)
    enc_w = enc.weight.detach().clone()
    dec_w = dec.weight.detach().clone()
    for _ in range(200):
        c_enc = GY.CMAX_DEFAULT * torch.tanh(alpha_enc)
        c_dec = GY.CMAX_DEFAULT * torch.tanh(alpha_dec)
        z = enc(x, c_enc, cold_curvature=False)
        x_hat = dec(z, c_dec, cold_curvature=False)
        loss = (x_hat - x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float((GY.CMAX_DEFAULT * torch.tanh(alpha_enc)).detach().abs().mean()) > 0.05
    assert float((GY.CMAX_DEFAULT * torch.tanh(alpha_dec)).detach().abs().mean()) > 0.05
    assert torch.equal(enc.weight, enc_w) and torch.equal(dec.weight, dec_w)


def test_single_batch_and_checkpoint_export_agree():
    model = _model(seed=3)
    x = torch.randn(64, 64)
    c_enc = torch.tensor([0.35, -0.35, 0.2, -0.2])
    c_dec = torch.tensor([-0.3, 0.3, -0.15, 0.15])
    with torch.no_grad():
        model.encoder.tail.saved_curvatures.copy_(c_enc)
        model.decoder.first.saved_curvatures.copy_(c_dec)
        batch_z = model.encoder(x, c_enc, cold_curvature=False)
        rows_z = torch.cat([model.encoder(x[i:i + 1], c_enc, cold_curvature=False)
                            for i in range(x.shape[0])])
        batch_tokens = model(x, curvatures=c_enc, decoder_curvatures=c_dec,
                             cold_curvature=False)[3]
        default_export = model.get_indices(x)
    assert torch.allclose(batch_z, rows_z, atol=1e-5, rtol=1e-6)
    assert torch.equal(batch_tokens, default_export)
    payload = {name: value.detach().clone() for name, value in model.state_dict().items()}
    reloaded = _model(seed=8)
    reloaded.load_state_dict(payload, strict=False)
    with torch.no_grad():
        got = reloaded.get_indices(x)
    assert torch.equal(default_export, got)


def test_gradients_reach_both_ends_head_and_both_curvature_groups():
    model = _model(seed=4)
    bank = GY.CurvBank()
    with torch.no_grad():
        bank.alpha_enc.fill_(0.5)
        bank.alpha_dec.fill_(-0.5)
    head = GC.build_readout(32, 32)
    x = torch.randn(32, 64)
    target = torch.randn(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    reconstructed, quant, _, _, quantized = model(
        x, curvatures=bank.curvatures_enc(),
        decoder_curvatures=bank.curvatures_dec(),
        cold_curvature=False, return_quantized=True)
    loss = (reconstructed.square().mean() + quant
            + GC.graph_coordinate_loss(head, quantized, target, valid))
    loss.backward()
    assert float(model.encoder.tail.weight.grad.abs().sum()) > 0.0
    assert float(model.decoder.first.weight.grad.abs().sum()) > 0.0
    assert float(model.decoder.first.bias.grad.abs().sum()) > 0.0
    assert float(head.weight.grad.abs().sum()) > 0.0
    assert float(bank.alpha_enc.grad.abs().sum()) > 0.0
    assert float(bank.alpha_dec.grad.abs().sum()) > 0.0
