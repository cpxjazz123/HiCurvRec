"""Issue #645 round 2: chain-then-rotation serial reconstruction VJP.

The #645 round-1 order (rotation VJP, then the per-level residual chain) was
tested and collapsed: ``||Q||/||e||`` ran away (1.0 -> 7.2 in 50 epochs) and the
L1/L2 occupancies fell to 1/5.  The corrected serial order feeds the decoder
gradient through the existing residual chain first and applies the author's
cumulative rotation and scale to the result: ``J_rotation^T (J_chain^T g)``.
The decoder value stays the cumulative hard Q and the identity-rotation case
must carry exactly one chain gradient.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import model.rot as rot_module  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
from train_config import load_train_config  # noqa: E402
import train_rqvae as entry  # noqa: E402


def _model_and_batch(seed: int = 0):
    torch.manual_seed(seed)
    config = load_train_config(TREE / "config/train_config.json")
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.train()
    return model, torch.randn(5, 768)


def _captured_tensors(model, x):
    captured = {}
    h_encoder = model.encoder.register_forward_hook(
        lambda module, inputs, output: captured.setdefault("e", output))
    h_decoder = model.decoder.register_forward_pre_hook(
        lambda module, inputs: captured.setdefault("decoder_input", inputs[0]))
    try:
        with torch.no_grad():
            model(x)
    finally:
        h_encoder.remove()
        h_decoder.remove()
    return captured["e"].detach(), captured["decoder_input"].detach()


def _wiring_vjp(model, x, g):
    """VJP from the decoder input back to the encoder output."""
    captured = {}
    h_encoder = model.encoder.register_forward_hook(
        lambda module, inputs, output: captured.setdefault("e", output))
    h_decoder = model.decoder.register_forward_pre_hook(
        lambda module, inputs: captured.setdefault("decoder_input", inputs[0]))
    try:
        model(x)
    finally:
        h_encoder.remove()
        h_decoder.remove()
    return torch.autograd.grad(captured["decoder_input"], captured["e"], g)[0]


def _chain_vjp(model, e0, g):
    e_chain = e0.clone().requires_grad_(True)
    quantized = model.rq(e_chain)[0]
    return torch.autograd.grad(quantized, e_chain, g)[0]


def _rotation_vjp(e0, q0, g):
    e_rot = e0.clone().requires_grad_(True)
    return torch.autograd.grad(RotationSTE.apply(e_rot, q0), e_rot, g)[0]


def _chain_then_rotation_reference(model, e0, g):
    q0 = model.rq(e0.clone())[0].detach()
    g_chain = _chain_vjp(model, e0, g)
    return _rotation_vjp(e0, q0, g_chain)


class _IdentityRotation(torch.autograd.Function):
    """A rotation that is exactly the identity in value and VJP."""

    @staticmethod
    def forward(ctx, e, q):
        return q

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def test_decoder_value_is_the_cumulative_hard_q():
    model, x = _model_and_batch()
    with torch.no_grad():
        encoded = model.encoder(x)
        quantized, _, _, _ = model.rq(encoded)
        expected = model.decoder(quantized)
        reconstructed, _, _, _ = model(x)
    assert torch.allclose(reconstructed, expected, atol=1e-6)


def test_reconstruction_vjp_is_chain_then_rotation():
    model, x = _model_and_batch(seed=3)
    e0, decoder_input = _captured_tensors(model, x)
    g = torch.randn_like(decoder_input)
    candidate = _wiring_vjp(model, x, g)
    reference = _chain_then_rotation_reference(model, e0, g)
    assert torch.allclose(candidate, reference, atol=1e-5), (
        (candidate - reference).abs().max().item())


def test_identity_rotation_does_not_double_the_chain_gradient():
    model, x = _model_and_batch(seed=5)
    e0, decoder_input = _captured_tensors(model, x)
    g = torch.randn_like(decoder_input)
    reference = _chain_vjp(model, e0, g)
    original = rot_module._CUMULATIVE_ROTATION
    rot_module._CUMULATIVE_ROTATION = _IdentityRotation
    try:
        candidate = _wiring_vjp(model, x, g)
    finally:
        rot_module._CUMULATIVE_ROTATION = original
    assert torch.allclose(candidate, reference, atol=1e-5), (
        (candidate - reference).abs().max().item())
