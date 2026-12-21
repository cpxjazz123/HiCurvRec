"""Gradient-path tests for the MotifGraphSID readout and RQ-VAE objective."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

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
    # Invalid rows must not contribute to the auxiliary scalar or head gradient.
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
    expected = torch.tensor(0.5) / 2.0  # first element quadratic (0.5), second zero
    assert torch.allclose(loss, expected)
