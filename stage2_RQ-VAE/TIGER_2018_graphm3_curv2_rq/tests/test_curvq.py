"""Issue #507: fixed curvature RQ equivalence, drift control and gradients."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm3_curv as GM3  # noqa: E402
from curvature import (CMAX_DEFAULT, CurvatureBank, dist_c, exp0, geodesic_sq,
                       s_iso_sq, safe_norm)  # noqa: E402
from model import RQVAE  # noqa: E402
from model.curvq import CurvRQLayer, CurvVQLayer  # noqa: E402
from model.layers import RQLayer, VQLayer  # noqa: E402


def _cfg(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_single_level_is_componentwise_equal_to_euclidean_at_zero_curvature():
    torch.manual_seed(0)
    plain = VQLayer(16, 8, beta=0.25).double()
    bank = CurvatureBank(1)
    curved = CurvVQLayer(16, 8, 0.25, -1.0, -1, bank, 0).double()
    curved.embed.weight.data.copy_(plain.embed.weight.data)
    x = torch.randn(12, 8, dtype=torch.float64)
    q_plain, loss_plain, _, idx_plain = plain(x)
    q_curv, loss_curv, _, idx_curv = curved(x)
    assert torch.equal(idx_plain, idx_curv)
    assert torch.allclose(q_plain, q_curv, atol=1e-7)
    assert torch.allclose(loss_plain, loss_curv, atol=1e-7)


def test_residual_stack_is_componentwise_equal_to_euclidean_at_zero_curvature():
    torch.manual_seed(1)
    cfg = _cfg()
    plain = RQLayer(cfg).double()
    curved = CurvRQLayer(cfg).double()
    for a, b in zip(plain.vq_layers, curved.vq_layers):
        b.embed.weight.data.copy_(a.embed.weight.data)
    x = torch.randn(24, cfg.codebook_dim, dtype=torch.float64)
    q_plain, loss_plain, _, tok_plain = plain(x)
    q_curv, loss_curv, _, tok_curv = curved(x)
    assert torch.equal(tok_plain, tok_curv)
    assert torch.allclose(q_plain, q_curv, atol=1e-7)
    assert torch.allclose(loss_plain, loss_curv, atol=1e-7)


def test_init_codebook_is_componentwise_equal_to_euclidean_at_zero_curvature():
    torch.manual_seed(2)
    cfg = _cfg()
    plain = RQLayer(cfg).double()
    curved = CurvRQLayer(cfg).double()
    x = torch.randn(96, cfg.codebook_dim, dtype=torch.float64)
    residual_plain = plain.init_codebook(x, x.device)
    residual_curv = curved.init_codebook(x, x.device)
    for a, b in zip(plain.vq_layers, curved.vq_layers):
        assert torch.allclose(a.embed.weight, b.embed.weight, atol=1e-6)
    assert torch.allclose(residual_plain, residual_curv, atol=1e-6)


def test_readout_loss_equals_euclidean_huber_at_zero_curvature():
    torch.manual_seed(3)
    head = GC.build_readout(8, 32)
    bank = CurvatureBank(3)
    quantized = torch.randn(16, 8)
    target = torch.randn(16, 32)
    valid = torch.ones(16, dtype=torch.bool)
    valid[3] = False
    euclid = GC.graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    curved = GM3.graph_curv_loss(head, quantized, target, valid, bank, weight=1.0)
    assert torch.allclose(euclid, curved, atol=1e-7)


def _pair_loss(x, y, alpha, dim, calibrated=True):
    c = CMAX_DEFAULT * torch.tanh(alpha)
    d2 = dist_c(exp0(x, c), exp0(y, c), c).pow(2)
    if calibrated:
        d2 = d2 / s_iso_sq(safe_norm(x), c, dim)
    return d2.mean() / dim


def test_isotropic_gaussian_has_no_first_order_curvature_drift():
    torch.manual_seed(4)
    dim, n = 32, 256
    points = torch.randn(n, dim)
    # Local isotropic neighbourhoods: each point's assigned code sits at a
    # small isotropic displacement, which is the regime the Jacobi factor
    # calibrates (far random pairs are a different, uncalibrated test).
    nearest = points + 0.1 * torch.randn(n, dim)

    def loss(alpha, calibrated):
        c = CMAX_DEFAULT * torch.tanh(alpha)
        d2 = dist_c(exp0(points, c), exp0(nearest, c), c).pow(2)
        if calibrated:
            d2 = d2 / s_iso_sq(safe_norm(points), c, dim)
        return d2.mean() / dim

    a_uncal = torch.zeros((), requires_grad=True)
    loss(a_uncal, False).backward()
    a_fixed = torch.zeros((), requires_grad=True)
    loss(a_fixed, True).backward()
    uncal = float(a_uncal.grad.abs())
    fixed = float(a_fixed.grad.abs())
    assert fixed < 0.1 * uncal, (fixed, uncal)


def _radial_pairs(n=64, dim=8, seed=5):
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(n, dim, generator=generator)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    radius = 0.3 + 0.7 * torch.rand(n, generator=generator)
    x = direction * radius.unsqueeze(-1)
    y = direction * (radius - 0.1).unsqueeze(-1)
    return x, y


def _tangential_pairs(n=64, dim=8, seed=6):
    generator = torch.Generator().manual_seed(seed)
    direction = torch.randn(n, dim, generator=generator)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    tangent = torch.randn(n, dim, generator=generator)
    tangent = tangent - (tangent * direction).sum(-1, keepdim=True) * direction
    tangent = tangent / tangent.norm(dim=-1, keepdim=True)
    angle = 0.3
    radius = 0.8
    x = direction * radius
    y = (torch.cos(torch.tensor(angle)) * direction + torch.sin(torch.tensor(angle)) * tangent) * radius
    return x, y


def _adapt(x, y, steps=200):
    alpha = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([alpha], lr=0.05)
    for _ in range(steps):
        value = _pair_loss(x, y, alpha, x.shape[-1])
        opt.zero_grad()
        value.backward()
        opt.step()
    return float(CMAX_DEFAULT * torch.tanh(alpha.detach()))


def test_calibrated_geometry_adapts_curvature_by_structure():
    c_radial = _adapt(*_radial_pairs())
    c_tangential = _adapt(*_tangential_pairs())
    assert c_radial < 0.0, c_radial
    assert c_tangential > 0.0, c_tangential


def test_code_selection_uses_the_geodesic_metric():
    torch.manual_seed(7)
    bank = CurvatureBank(1)
    with torch.no_grad():
        bank.alpha[0] = torch.atanh(torch.tensor(0.2 / bank.cmax))
    layer = CurvVQLayer(16, 8, 0.25, -1.0, -1, bank, 0)
    x = torch.randn(20, 8) * 0.3
    c = bank.c()[0]
    p = exp0(x, c)
    q = exp0(layer.get_code_embs(), c)
    geo = dist_c(p[:, None, :], q[None, :, :], c).pow(2)
    _, _, _, idx = layer(x)
    assert torch.equal(idx.view(-1), torch.argmin(geo, dim=-1))


def test_every_parameter_participates_in_the_cold_ramp_backward():
    torch.manual_seed(8)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(16, 8)
    reconstructed, quant, _, _ = model(x)
    total = reconstructed.square().mean() + quant + 0.0 * model.rq.bank.c_graph()
    total.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_curvature_parameters_receive_finite_nonzero_gradients():
    torch.manual_seed(9)
    model = RQVAE(_cfg(), in_dim=8)
    head = GC.build_readout(8, 32)
    x = torch.randn(32, 8)
    _, quant, _, _, quantized = model(x, return_quantized=True)
    loss = quant + GM3.graph_curv_loss(head, quantized, torch.randn(32, 32),
                                      torch.ones(32, dtype=torch.bool),
                                      model.rq.bank, weight=1.0)
    loss.backward()
    assert model.rq.bank.alpha.grad is not None
    assert bool(torch.isfinite(model.rq.bank.alpha.grad).all())
    assert float(model.rq.bank.alpha.grad.abs().sum()) > 0.0
    assert float(model.rq.bank.alpha_graph.grad.abs()) > 0.0


def test_layer_vq_loss_has_no_first_order_drift_on_local_isotropic_pairs():
    torch.manual_seed(10)
    dim, n = 32, 128
    bank = CurvatureBank(1)
    layer = CurvVQLayer(n, dim, 0.25, -1.0, -1, bank, 0)
    points = torch.randn(n, dim)
    with torch.no_grad():
        layer.embed.weight.copy_(points + 0.1 * torch.randn(n, dim))
    _, loss, _, _ = layer(points)
    loss.backward()
    grad = bank.alpha.grad
    assert grad is not None and bool(torch.isfinite(grad).all())
    assert abs(float(grad[0])) < 1e-3, float(grad[0])
