"""Hard-quantized readout, gradient route and auxiliary-off tests."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as G  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _model_and_batch(seed=0):
    torch.manual_seed(seed)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(6, 8)
    return model, x


def test_forward_returns_the_public_cumulative_hard_quantized_tensor():
    model, x = _model_and_batch()
    reconstructed, quant_loss, unused, tokens, quantized = model(x, return_quantized=True)
    expected = sum(model.rq.vq_layers[level].embed_code(tokens[:, level])
                   for level in range(3))
    assert quantized.shape == (6, 8)
    assert torch.allclose(quantized, expected)
    assert not torch.allclose(quantized, model.encoder(x))
    # A hard lookup: changing the selected codebook rows changes quantized.
    before = quantized[0].detach().clone()
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight[tokens[0, 0]] += 1.0
    _, _, _, _, quantized2 = model(x, return_quantized=True)
    assert not torch.allclose(before, quantized2[0])


def test_head_and_encoder_receive_nonzero_finite_gradients():
    model, x = _model_and_batch(seed=1)
    _, _, _, _, quantized = model(x, return_quantized=True)
    head = G.build_readout(8, G.RANK)
    target = torch.randn(6, G.RANK)
    valid = torch.tensor([True, True, True, False, True, False])
    loss = G.graph_coordinate_loss(head, quantized, target, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
    assert float(head.weight.grad.abs().sum()) > 0.0
    encoder = next(model.encoder.parameters())
    assert encoder.grad is not None and torch.isfinite(encoder.grad).all()
    assert float(encoder.grad.abs().sum()) > 0.0
    # The hard codebook lookup is not a differentiable path for this term.
    codebook = model.rq.vq_layers[0].embed.weight
    assert codebook.grad is None or float(codebook.grad.abs().sum()) == 0.0


def test_isolated_only_batch_does_not_update_head_or_encoder():
    model, x = _model_and_batch(seed=2)
    _, _, _, _, quantized = model(x, return_quantized=True)
    head = G.build_readout(8, G.RANK)
    target = torch.randn(6, G.RANK)
    valid = torch.zeros(6, dtype=torch.bool)
    loss = G.graph_coordinate_loss(head, quantized, target, valid)
    assert float(loss.detach()) == 0.0
    loss.backward()
    if head.weight.grad is not None:
        assert float(head.weight.grad.abs().sum()) == 0.0
    for parameter in model.encoder.parameters():
        if parameter.grad is not None:
            assert float(parameter.grad.abs().sum()) == 0.0


def test_zero_weight_returns_zero_and_no_gradient():
    model, x = _model_and_batch(seed=3)
    _, _, _, _, quantized = model(x, return_quantized=True)
    head = G.build_readout(8, G.RANK)
    target = torch.randn(6, G.RANK)
    valid = torch.ones(6, dtype=torch.bool)
    loss = G.graph_coordinate_loss(head, quantized, target, valid, weight=0.0)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert head.weight.grad is None or float(head.weight.grad.abs().sum()) == 0.0


def test_head_is_registered_in_the_existing_optimizer_and_steps():
    model, x = _model_and_batch(seed=4)
    head = G.build_readout(8, G.RANK)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    before = head.weight.detach().clone()
    _, _, _, _, quantized = model(x, return_quantized=True)
    loss = G.graph_coordinate_loss(head, quantized, torch.randn(6, G.RANK),
                                   torch.ones(6, dtype=torch.bool))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert not torch.allclose(before, head.weight.detach())


def test_public_four_tuple_forward_is_unchanged_when_not_requested():
    model, x = _model_and_batch(seed=5)
    out = model(x)
    assert len(out) == 4
    reconstructed, quant_loss, unused, tokens = out
    assert reconstructed.shape == x.shape
    assert tokens.shape == (6, 3)
