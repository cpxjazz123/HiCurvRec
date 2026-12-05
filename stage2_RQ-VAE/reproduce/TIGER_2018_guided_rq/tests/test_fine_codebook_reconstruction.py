"""Issue #697: fine-level selected code vectors receive the direct reconstruction edge.

Reference: Guided SID arXiv:2609.22227v1 sections 3.1-3.2 and Figure 1: the
selected codewords sum to the decoder input and the per-item squared L2 drives
training; the gradient reaches both codebooks through the straight-through
estimator.  The reference below is restricted to the direct edge: collect the
fixed hard-selected code vectors, sum them, decode, and backpropagate the same
per-item squared L2.  It makes no assumption about the rest of the STE Jacobian.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from losses import build_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _reference(reconstructed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    squared = (reconstructed - target) ** 2
    if squared.dim() > 1:
        squared = squared.flatten(1).sum(dim=-1)
    return squared.mean()


def _model():
    config = SimpleNamespace(hidden_sizes=[8], codebook_dim=2, codebook_num=3,
                             codebook_size=4, vq_type="vq", beta=0.25,
                             sk_epsilon=0.003, sk_iters=10, dropout=0.0)
    torch.manual_seed(0)
    model = RQVAE(config, in_dim=8)
    basis = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    with torch.no_grad():
        model.rq.vq_layers[0].embed.weight.copy_(basis)
        model.rq.vq_layers[1].embed.weight.copy_(0.35 * basis)
        model.rq.vq_layers[2].embed.weight.copy_(0.20 * basis)
    return model


def _target():
    base = torch.tensor(
        [[1.0, 0.5, 0.0, -1.0, 0.25, 0.75, -0.5, 0.0],
         [0.0, 1.0, -0.5, 0.25, 0.5, -1.0, 0.75, 0.0],
         [-1.0, 0.0, 0.5, 1.0, -0.25, 0.5, 0.0, 0.75],
         [0.25, -0.5, 1.0, 0.0, -1.0, 0.25, 0.5, 0.0]],
        dtype=torch.float32)
    # Duplicate rows so repeated selected indices must accumulate.
    return torch.cat([base, base[:2]], dim=0)


def _first_codes():
    return torch.tensor([0, 1, 2, 1, 0, 1], dtype=torch.long)


def _grads(model):
    return [layer.embed.weight.grad.clone()
            if layer.embed.weight.grad is not None else None
            for layer in model.rq.vq_layers]


def test_fine_level_selected_rows_receive_direct_reconstruction_gradient():
    model = _model()
    target = _target()
    first_codes = _first_codes()
    reconstructed, parts, _, tokens = model(target, first_codes=first_codes)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    _, components = criterion(reconstructed, target, parts)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = _grads(model)

    model.zero_grad(set_to_none=True)
    selected_sum = sum(layer.embed_code(tokens[:, level])
                       for level, layer in enumerate(model.rq.vq_layers))
    reference = _reference(model.decoder(selected_sum), target)
    reference.backward()
    expected = _grads(model)

    assert abs(float(components["reconstruction"]) - float(reference)) <= 1e-6
    for level, (candidate, wanted) in enumerate(zip(got, expected)):
        assert candidate is not None and wanted is not None
        assert torch.allclose(candidate, wanted, atol=1e-6), (
            f"level {level} selected-row reconstruction gradient differs: "
            f"max error {(candidate - wanted).abs().max().item():.3e}")
        selected = tokens[:, level].unique()
        assert candidate[selected].abs().sum() > 0
        unselected = torch.ones(candidate.shape[0], dtype=torch.bool)
        unselected[selected] = False
        assert torch.count_nonzero(candidate[unselected]) == 0


def test_fine_codebook_edge_keeps_encoder_decoder_gradients():
    """The added direct codebook edge must not reroute encoder/decoder gradients."""
    model = _model()
    target = _target()
    first_codes = _first_codes()
    reconstructed, parts, _, tokens = model(target, first_codes=first_codes)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    _, components = criterion(reconstructed, target, parts)

    model.zero_grad(set_to_none=True)
    components["reconstruction"].backward(retain_graph=True)
    got = {name: param.grad.clone() for name, param in model.named_parameters()
           if name.startswith(("encoder.", "decoder.")) and param.grad is not None}

    # Control: the previous STE path with the selected code vectors detached, so
    # the codebook edge is absent and the encoder/decoder path is unchanged.
    model.zero_grad(set_to_none=True)
    residual = model.encoder(target)
    quantized = torch.zeros_like(residual)
    for level, layer in enumerate(model.rq.vq_layers):
        code = layer.embed_code(tokens[:, level]).detach()
        if level == 0:
            quant = code
            residual = residual - quant
        else:
            quant = residual + (code - residual).detach()
            residual = residual - quant
        quantized = quantized + quant
    control = _reference(model.decoder(quantized), target)
    control.backward()
    expected = {name: param.grad.clone() for name, param in model.named_parameters()
                if name.startswith(("encoder.", "decoder.")) and param.grad is not None}

    assert set(got) == set(expected)
    error = max(float((got[name] - expected[name]).abs().max()) for name in got)
    assert error <= 1e-6
