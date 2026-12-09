"""Issue #967: curvature-gated L2 residual supervision.

``quantized_prefix`` is the cumulative two-level quantised embedding; the gated
loss is ``lambda2 * g * L_L2`` with ``g`` the frozen target gain.  ``g = 0`` must
be exactly zero and bitwise neutral for the gradient.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402


def _config(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_quantized_prefix_matches_the_manual_two_level_sum():
    torch.manual_seed(0)
    model = RQVAE(_config(), in_dim=8)
    x = torch.randn(6, 8)
    expected = None
    encoded = model.encoder(x)
    residual = encoded
    total = torch.zeros_like(encoded)
    for layer in model.rq.vq_layers[:2]:
        quant, _, _, _ = layer(residual)
        residual = residual - quant
        total = total + quant
    expected = total
    got = T.quantized_prefix(model, x, levels=2)
    assert torch.allclose(got, expected, atol=0.0, rtol=0.0)
    # A one-level prefix differs from the two-level cumulative sum.
    one = T.quantized_prefix(model, x, levels=1)
    assert not torch.allclose(one, got)


def test_zero_gate_returns_exact_zero_and_is_gradient_neutral():
    torch.manual_seed(1)
    aux = torch.randn((), requires_grad=True)
    zero = T.l2_gated_loss(aux, 0.0)
    assert float(zero.detach()) == 0.0
    assert zero.requires_grad is False and zero.grad_fn is None  # disconnected from aux


def test_zero_gate_is_bitwise_neutral_for_the_total_loss():
    torch.manual_seed(2)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 4)
    x = torch.randn(5, 8)
    recon, quant, _, _, quantized = model(x, return_quantized=True)
    base, _ = model.compute_loss(x, recon, quant)
    target = torch.randn(5, 4)
    valid = torch.ones(5, dtype=torch.bool)
    aux = GC.graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    total_zero = base + T.l2_gated_loss(aux, 0.0)
    base.backward(retain_graph=True)
    grads_base = [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    total_zero.backward()
    for before, parameter in zip(grads_base, model.parameters()):
        if before is None:
            assert parameter.grad is None
        else:
            assert torch.equal(before, parameter.grad)


def test_positive_gate_scales_the_auxiliary_loss_and_propagates_gradients():
    torch.manual_seed(3)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 4)
    x = torch.randn(6, 8)
    _, _, _, _, quantized = model(x, return_quantized=True)
    prefix = T.quantized_prefix(model, x, levels=2)
    target = torch.randn(6, 4)
    valid = torch.ones(6, dtype=torch.bool)
    aux = GC.graph_coordinate_loss(head, prefix, target, valid, weight=1.0)
    gated = T.l2_gated_loss(aux, 0.19803038547465807)
    assert float(gated.detach()) == pytest.approx(0.02 * 0.19803038547465807 * float(aux.detach()), rel=5e-7)
    gated.backward()
    head_grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert head_grads and sum(float(g.abs().sum()) for g in head_grads) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0
               for name, p in model.named_parameters() if name.startswith("encoder."))


def test_gate_zero_keeps_the_aux_branch_out_of_the_graph():
    torch.manual_seed(4)
    aux = torch.rand(()) * 0.5
    for _ in range(3):
        scaled = T.l2_gated_loss(aux, 0.0)
        assert scaled.item() == 0.0
        assert scaled.grad_fn is None
