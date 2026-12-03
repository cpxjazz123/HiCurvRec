"""Issue #509: product manifold invariants, adaptation and safety."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import productcurv as PC  # noqa: E402
from curvature import dist_c, exp0  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_pairs_are_deterministic_and_have_no_self_pairs():
    left, right = PC.pair_indices(37)
    assert left.shape == right.shape == (PC.PAIR_OFFSETS * 37,)
    assert torch.equal(left, PC.pair_indices(37)[0])
    assert torch.all(left != right)
    assert int(left.max()) < 37 and int(right.max()) < 37
    assert PC.pair_indices(1) is None


def test_per_factor_rms_normalization_is_exact():
    torch.manual_seed(0)
    vector = torch.randn(24, 32)
    prod = PC.ProductCurv()
    with torch.no_grad():
        prod.alpha_h.fill_(0.7)
        prod.alpha_s.fill_(-0.4)
        prod.gamma.copy_(torch.tensor([0.3, -0.2, 0.1]))
    left, right = PC.pair_indices(24)
    d_h, d_e, d_s = prod.factor_distances(vector, left, right)
    for distance in (d_h, d_e, d_s):
        normalized = PC.rms_normalize(distance)
        assert abs(float(normalized.pow(2).mean().detach()) - 1.0) < 1e-5
    d2 = (PC._product_sq(prod, vector, left, right))
    assert abs(float(d2.mean().detach()) - 1.0) < 1e-5


def test_zero_lambda_is_the_graphm3_loss_in_value_and_gradient():
    torch.manual_seed(1)
    head = GC.build_readout(8, 32)
    prod = PC.ProductCurv()
    quantized = torch.randn(16, 8)
    target = torch.randn(16, 32)
    valid = torch.ones(16, dtype=torch.bool)
    valid[3] = False
    plain = GC.graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    product = PC.product_graph_loss(head, prod, quantized, target, valid,
                                    weight=1.0, lam_rel=0.0)
    assert abs(float(plain) - float(product)) < 1e-6
    plain.backward(retain_graph=True)
    head_grad_plain = head.weight.grad.detach().clone()
    head.weight.grad = None
    product.backward()
    assert torch.allclose(head.weight.grad, head_grad_plain, atol=1e-6)
    assert prod.alpha_h.grad is None and prod.gamma.grad is None


def _fit_geometry(rows: torch.Tensor, reference: torch.Tensor, steps: int = 400):
    prod = PC.ProductCurv()
    left, right = PC.pair_indices(rows.shape[0])
    target = reference / reference.pow(2).mean().sqrt()
    opt = torch.optim.Adam([prod.alpha_h, prod.alpha_s, prod.gamma], lr=0.05)
    initial = None
    for step in range(steps):
        d_h, d_e, d_s = prod.factor_distances(rows, left, right)
        d_h = PC.rms_normalize(d_h)
        d_e = PC.rms_normalize(d_e)
        d_s = PC.rms_normalize(d_s)
        gate = prod.gate()
        distance = torch.sqrt(gate[0] * d_h * d_h + gate[1] * d_e * d_e
                              + gate[2] * d_s * d_s + 1e-12)
        loss = (distance - target).pow(2).mean()
        if initial is None:
            initial = float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(prod.gate()[0]), float(prod.gate()[2]), initial, float(loss.detach())


def test_gate_prefers_the_hyperbolic_factor_on_negative_curvature_distances():
    torch.manual_seed(2)
    v_h = 0.8 * torch.randn(28, PC.DIM_H)
    rows = torch.cat([v_h, torch.zeros(28, PC.DIM_E), torch.zeros(28, PC.DIM_S)], dim=1)
    c0 = PC.CMAX_DEFAULT / 2.0
    points = exp0(PC.radial_compress(v_h), torch.tensor(-c0))
    left, right = PC.pair_indices(28)
    reference = dist_c(points[left], points[right], torch.tensor(-c0))
    w_h, w_s, initial, final = _fit_geometry(rows, reference)
    assert final < initial
    assert w_h > w_s, (w_h, w_s)


def test_gate_prefers_the_spherical_factor_on_positive_curvature_distances():
    torch.manual_seed(3)
    v_s = 0.8 * torch.randn(28, PC.DIM_S)
    rows = torch.cat([torch.zeros(28, PC.DIM_H), torch.zeros(28, PC.DIM_E), v_s], dim=1)
    c0 = PC.CMAX_DEFAULT / 2.0
    points = exp0(PC.radial_compress(v_s), torch.tensor(c0))
    left, right = PC.pair_indices(28)
    reference = dist_c(points[left], points[right], torch.tensor(c0))
    w_h, w_s, initial, final = _fit_geometry(rows, reference)
    assert final < initial
    assert w_s > w_h, (w_h, w_s)


def test_heavy_tails_and_coincident_points_keep_the_loss_and_gradients_finite():
    torch.manual_seed(4)
    head = GC.build_readout(8, 32)
    prod = PC.ProductCurv()
    quantized = torch.randn(40, 8)
    quantized[0] = 0.0  # exact coincident origin: radial compression must stay finite
    target = torch.full((40, 32), 100.0) * torch.randn(40, 32).sign()
    target[1] = target[0]
    target[2] = target[0]
    valid = torch.ones(40, dtype=torch.bool)
    loss, parts = PC.product_graph_loss(head, prod, quantized, target, valid,
                                        weight=0.02, return_parts=True)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in list(head.parameters())
               + list(prod.parameters()) if p.grad is not None)
    vectors = head(quantized)
    for name, value in (("H", PC.radial_compress(vectors[..., :PC.DIM_H])),
                        ("S", PC.radial_compress(vectors[..., PC.DIM_H + PC.DIM_E:]))):
        assert float(value.norm(dim=-1).max()) <= PC.RMAX_DEFAULT + 1e-5, name
    assert parts["coord"] >= 0.0 and parts["rel"] >= 0.0


def test_geometry_and_encoder_receive_nonzero_gradients():
    torch.manual_seed(5)
    model = RQVAE(_cfg(), in_dim=8)
    head = GC.build_readout(8, 32)
    prod = PC.ProductCurv()
    x = torch.randn(32, 8)
    _, quant, _, _, quantized = model(x, return_quantized=True)
    loss = quant + PC.product_graph_loss(head, prod, quantized, torch.randn(32, 32),
                                         torch.ones(32, dtype=torch.bool), weight=1.0)
    loss.backward()
    encoder = [p for name, p in model.named_parameters()
               if name.startswith("encoder.") and p.grad is not None]
    assert encoder and any(float(p.grad.abs().sum()) > 0.0 for p in encoder)
    for name in ("alpha_h", "alpha_s", "gamma"):
        grad = getattr(prod, name).grad
        assert grad is not None and bool(torch.isfinite(grad).all())
        assert float(grad.abs().sum()) > 0.0, name


def test_zero_weight_returns_zero_and_touches_no_parameter():
    torch.manual_seed(6)
    model = RQVAE(_cfg(), in_dim=8)
    head = GC.build_readout(8, 32)
    prod = PC.ProductCurv()
    x = torch.randn(12, 8)
    reconstructed, quant, _, _ = model(x)
    base, _ = model.compute_loss(x, reconstructed, quant)
    zero = PC.product_graph_loss(head, prod, x, torch.zeros(12, 32),
                                 torch.ones(12, dtype=torch.bool), weight=0.0)
    assert float(zero.detach()) == 0.0
    (base + zero).backward()
    assert head.weight.grad is None or float(head.weight.grad.abs().sum()) == 0.0
    assert prod.gamma.grad is None or float(prod.gamma.grad.abs().sum()) == 0.0


def test_a_degenerate_single_row_batch_stays_finite():
    head = GC.build_readout(8, 32)
    prod = PC.ProductCurv()
    quantized = torch.randn(1, 8)
    valid = torch.ones(1, dtype=torch.bool)
    loss = PC.product_graph_loss(head, prod, quantized, torch.randn(1, 32), valid, weight=1.0)
    assert torch.isfinite(loss)
