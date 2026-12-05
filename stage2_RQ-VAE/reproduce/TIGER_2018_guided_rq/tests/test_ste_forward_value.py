"""Issue #701: the free-level STE must forward the exact hard codeword.

The old free-level STE computed ``x + (x_q - x).detach()``.  In float32 the
difference is rounded before it is added back, so for ``x=1`` and ``x_q=2^-26``
the forward value is ``0`` instead of the looked-up codeword.  This test builds
a real RQVAE whose only nonzero selected codeword is 2^-26, compares the
decoder input with an independent hard-select/lookup/residual-sum reference,
and exercises train/eval/no-grad/export paths.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402


def _counterexample_model():
    config = SimpleNamespace(hidden_sizes=[1], codebook_dim=1, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=1)
    tiny = 2.0 ** -26
    with torch.no_grad():
        # Encoder constant 1: Linear(0, 1) -> ReLU -> Linear(1, 0).
        linears = [module for module in model.encoder.mlp
                   if isinstance(module, nn.Linear)]
        linears[0].weight.zero_()
        linears[0].bias.fill_(1.0)
        linears[1].weight.fill_(1.0)
        linears[1].bias.zero_()
        # Identity decoder exposes the decoder input bit for bit.
        linears = [module for module in model.decoder.mlp
                   if isinstance(module, nn.Linear)]
        for module in linears:
            module.weight.fill_(1.0)
            module.bias.zero_()
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[1].embed.weight.copy_(
            torch.tensor([[tiny], [3.0], [4.0], [5.0]]))
        model.rq.vq_layers[2].embed.weight.zero_()
    model.eval()
    return model


def _hard_reference(model, inputs, first_codes):
    """Hard select, look up, subtract the real codeword and sum the levels."""
    encoded = model.encoder(inputs)
    residual = encoded
    total = torch.zeros_like(encoded)
    tokens = []
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            indices = first_codes
        else:
            indices = torch.argmin(layer._distances(residual.view(-1, layer.dim)),
                                   dim=-1)
        code = layer.embed_code(indices).view_as(encoded)
        tokens.append(indices)
        total = total + code
        residual = residual - code
    return total, torch.stack(tokens, dim=1), model.decoder(total)


def test_free_level_ste_forwards_the_exact_hard_codeword():
    model = _counterexample_model()
    inputs = torch.zeros(1, 1, dtype=torch.float32)
    first_codes = torch.zeros(1, dtype=torch.long)
    hard_sum, reference_tokens, reference_reconstruction = _hard_reference(
        model, inputs, first_codes)

    model.train()
    train_reconstruction, _, _, train_tokens = model(inputs, first_codes=first_codes)
    model.eval()
    eval_reconstruction, _, _, eval_tokens = model(inputs, first_codes=first_codes)
    with torch.no_grad():
        no_grad_reconstruction, _, _, no_grad_tokens = model(
            inputs, first_codes=first_codes)
        export_tokens = model.get_indices(inputs, first_codes=first_codes)

    assert float(hard_sum[0, 0]) == 2.0 ** -26
    assert torch.equal(train_tokens, reference_tokens)
    assert torch.equal(eval_tokens, reference_tokens)
    assert torch.equal(no_grad_tokens, reference_tokens)
    assert torch.equal(export_tokens, reference_tokens)
    # Train/eval/no-grad can agree with each other and still be wrong; the
    # independent hard lookup is the reference.
    assert torch.equal(train_reconstruction, reference_reconstruction)
    assert torch.equal(eval_reconstruction, reference_reconstruction)
    assert torch.equal(no_grad_reconstruction, reference_reconstruction)


def test_each_free_layer_forwards_exact_hard_lookup():
    model = _counterexample_model()
    inputs = torch.zeros(1, 1, dtype=torch.float32)
    first_codes = torch.zeros(1, dtype=torch.long)
    residual = model.encoder(inputs)
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            output, _, _, indices = layer(residual, forced_indices=first_codes)
        else:
            output, _, _, indices = layer(residual)
        hard = layer.embed_code(indices).view_as(residual)
        assert torch.equal(output, hard)
        residual = residual - hard


def test_ste_keeps_identity_and_codebook_stop_gradients():
    model = _counterexample_model()
    inputs = torch.zeros(1, 1, dtype=torch.float32)
    layer = model.rq.vq_layers[1]
    encoder_linears = [module for module in model.encoder.mlp
                       if isinstance(module, nn.Linear)]

    residual = model.encoder(inputs)
    output, _, _, _ = layer(residual)
    model.zero_grad(set_to_none=True)
    output.backward(torch.tensor([[2.0]]))
    # Identity edge to the encoder; no direct edge to the looked-up row.
    assert torch.isclose(encoder_linears[1].weight.grad, torch.tensor(2.0))
    assert layer.embed.weight.grad is None

    model.zero_grad(set_to_none=True)
    residual = model.encoder(inputs)
    _, parts, _, _ = layer(residual)
    parts[0].backward()
    assert any(param.grad is not None for param in model.encoder.parameters())
    assert layer.embed.weight.grad is None

    model.zero_grad(set_to_none=True)
    residual = model.encoder(inputs)
    _, parts, _, _ = layer(residual)
    parts[1].backward()
    assert layer.embed.weight.grad is not None
    assert torch.count_nonzero(layer.embed.weight.grad) > 0
    assert all(param.grad is None for param in model.encoder.parameters())
