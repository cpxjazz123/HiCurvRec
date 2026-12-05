"""Issue #703: squared Euclidean hard selection must not cancel to a false tie.

The old expansion ||r||^2 - 2 r.c + ||c||^2 evaluates in float32.  For
r=(1,0), c0=(1,2^-13) and c1=(1,0), both old distances round to 0, so the hard
argmin picks the earlier c0.  The direct coordinate difference gives c0=2^-26
and c1=0, so c1 must win.  This test exercises the real RQVAE forward/export
and an actual exact tie (where the lower index must still win).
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


def _model(swap_codes: bool = False):
    config = SimpleNamespace(hidden_sizes=[32], codebook_dim=32, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=32)
    with torch.no_grad():
        # Encoder constant [1, 0, ..., 0] from zero input.
        linears = [module for module in model.encoder.mlp
                   if isinstance(module, nn.Linear)]
        linears[0].weight.zero_()
        linears[0].bias.zero_()
        linears[0].bias[0] = 1.0
        linears[1].weight.copy_(torch.eye(32))
        linears[1].bias.zero_()
        # Identity decoder for the first coordinate; other coordinates are zero.
        for module in model.decoder.mlp:
            if isinstance(module, nn.Linear):
                module.weight.copy_(torch.eye(32))
                module.bias.zero_()
        model.rq.vq_layers[0].embed.weight.zero_()
        model.rq.vq_layers[2].embed.weight.zero_()
        c0 = torch.zeros(32)
        c0[0] = 1.0
        c0[1] = 2.0 ** -13
        c1 = torch.zeros(32)
        c1[0] = 1.0
        far0 = torch.zeros(32)
        far0[0] = 100.0
        far1 = torch.zeros(32)
        far1[0] = 200.0
        rows = [c0, c1, far0, far1]
        if swap_codes:
            rows = [c1, c0, far0, far1]
        model.rq.vq_layers[1].embed.weight.copy_(torch.stack(rows))
    model.eval()
    return model


def _inputs():
    return torch.zeros(1, 32, dtype=torch.float32)


def _direct_distances(latent, codebook):
    return (latent[:, None, :] - codebook[None, :, :]).pow(2).sum(dim=-1)


def _direct_tokens(model, first_codes):
    encoded = model.encoder(_inputs())
    residual = encoded
    total = torch.zeros_like(encoded)
    tokens = []
    for level, layer in enumerate(model.rq.vq_layers):
        if level == 0:
            indices = first_codes
        else:
            distances = _direct_distances(residual, layer.get_code_embs())
            indices = torch.argmin(distances, dim=-1)
        code = layer.embed_code(indices).view_as(encoded)
        tokens.append(indices)
        total = total + code
        residual = residual - code
    return torch.stack(tokens, dim=1), total, model.decoder(total)


def test_direct_distance_rejects_the_expansion_false_tie():
    model = _model()
    latent = model.encoder(_inputs())
    layer = model.rq.vq_layers[1]
    got = layer._distances(latent)
    expected = _direct_distances(latent, layer.get_code_embs())
    assert torch.equal(got, expected)
    assert float(expected[0, 0]) == 2.0 ** -26
    assert float(expected[0, 1]) == 0.0


def test_forward_and_export_select_the_direct_reference_code():
    for swap in (False, True):
        model = _model(swap_codes=swap)
        first = torch.zeros(1, dtype=torch.long)
        reference_tokens, reference_total, reference_reconstruction = _direct_tokens(
            model, first)
        reconstruction, _, _, tokens = model(_inputs(), first_codes=first)
        with torch.no_grad():
            exported = model.get_indices(_inputs(), first_codes=first)
        assert torch.equal(tokens, reference_tokens)
        assert torch.equal(exported, reference_tokens)
        assert torch.equal(tokens[:, 0], first)
        assert torch.equal(reconstruction, reference_reconstruction)
        assert torch.equal(reconstruction, model.decoder(reference_total))


def test_true_tie_keeps_the_lower_index():
    model = _model()
    with torch.no_grad():
        model.rq.vq_layers[1].embed.weight[1].copy_(
            model.rq.vq_layers[1].embed.weight[0])
    latent = model.encoder(_inputs())
    layer = model.rq.vq_layers[1]
    got = layer._distances(latent)
    expected = _direct_distances(latent, layer.get_code_embs())
    assert torch.equal(got, expected)
    assert torch.equal(torch.argmin(got, dim=-1), torch.argmin(expected, dim=-1))
    assert int(torch.argmin(got, dim=-1)) == 0
