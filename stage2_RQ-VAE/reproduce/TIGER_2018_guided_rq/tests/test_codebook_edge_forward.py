"""Issue #698: the zero-forward codebook edge must not perturb the hard sum.

The first implementation of the Issue #697 direct edge evaluated
``quantized_x + codebook_direct - codebook_direct.detach()`` from left to
right, so the hard vector sum was rounded after adding a larger partial sum.
This test builds a real float32 RQVAE whose selected codewords are -1, +1 and
2^-25 on one coordinate: the hard sum is 2^-25, but the fine-level direct sum
rounds to 1, and the left-to-right expression returns 0.  The decoder is the
identity, so its output exposes the decoder input bit for bit.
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
    config = SimpleNamespace(hidden_sizes=[2], codebook_dim=2, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=2)
    identity = torch.eye(2)
    tiny = torch.tensor(2.0 ** -25, dtype=torch.float32)
    with torch.no_grad():
        # Encoder is identically zero, so the forced first code is followed by
        # residuals chosen directly by the three fixed codebooks.
        for module in model.encoder.mlp:
            if isinstance(module, nn.Linear):
                module.weight.zero_()
                module.bias.zero_()
        # Decoder is the identity, exposing the decoder input bit for bit.
        linears = [module for module in model.decoder.mlp
                   if isinstance(module, nn.Linear)]
        for module in linears:
            module.weight.copy_(identity)
            module.bias.zero_()
        basis = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        model.rq.vq_layers[0].embed.weight.copy_(
            torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]))
        model.rq.vq_layers[1].embed.weight.copy_(
            torch.tensor([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]))
        model.rq.vq_layers[2].embed.weight.copy_(
            torch.tensor([[tiny.item(), 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]))
    model.eval()
    return model


def test_zero_forward_edge_preserves_decoder_input_bits():
    model = _counterexample_model()
    target = torch.zeros(1, 2, dtype=torch.float32)
    first_codes = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        no_grad_reconstruction, _, _, no_grad_tokens = model(
            target, first_codes=first_codes)
        hard_sum = sum(layer.embed_code(no_grad_tokens[:, level])
                       for level, layer in enumerate(model.rq.vq_layers))
        hard_reconstruction = model.decoder(hard_sum)

    grad_reconstruction, _, _, grad_tokens = model(target, first_codes=first_codes)

    assert torch.equal(no_grad_tokens, grad_tokens)
    assert torch.equal(grad_tokens[:, 0], first_codes)
    # The hard sum is 2^-25 on the active coordinate; the fine-level direct sum
    # rounds to 1 and the old left-to-right expression cancels it to 0.
    assert float(hard_reconstruction[0, 0]) == 2.0 ** -25
    assert torch.equal(no_grad_reconstruction, hard_reconstruction)
    assert torch.equal(grad_reconstruction, hard_reconstruction)
