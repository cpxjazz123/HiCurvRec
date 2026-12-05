"""Issue #666: one stop-gradient rotation carries the decoder gradient.

The author path (rotation_trick@99104924, ``forward(rot=True)``) passes the
decoder reconstruction gradient through exactly one rotation + scale computed
from the encoder output and the hard code.  For the RQ stack the hard code at
the decoder boundary is the cumulative Q.  The old candidate added the
per-level residual-chain VJP in parallel; these tests demonstrate that
difference and pin the single-rotation path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
import train_rqvae as entry  # noqa: E402

TOLERANCE = 1e-6


def _model_and_inputs(seed: int = 17):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    x = torch.randn(8, 768)
    return model, x


def _decoder_input_vjp(model, x, grad):
    """d(decoder input)/d(encoder output) for a fixed upstream gradient."""
    captured = {}
    enc_hook = model.encoder.register_forward_hook(
        lambda module, inputs, output: captured.setdefault("e", output))
    dec_hook = model.decoder.register_forward_pre_hook(
        lambda module, inputs: captured.setdefault("d", inputs[0]))
    try:
        model(x)
    finally:
        enc_hook.remove()
        dec_hook.remove()
    vjp = torch.autograd.grad(captured["d"], captured["e"], grad)[0]
    return vjp, captured["d"], captured["e"]


def _author_vjp(e, q, grad):
    """Independent autograd of the author's single rotation + scale.

    ``get_very_efficient_rotation`` computes
    ``x - 2(x.w)w + 2(x.u_det)q_hat_det`` with w and q_hat detached and then
    multiplies by the detached norm ratio ``||q||/(||x|| + 1e-6)``.
    """
    e = e.detach().clone().requires_grad_(True)
    q = q.detach()
    eps = 1e-6
    ne = e.norm(dim=-1, keepdim=True)
    nq = q.norm(dim=-1, keepdim=True)
    u = e / (ne + eps)
    qn = q / (nq + eps)
    w = ((u + qn) / (u + qn).norm(dim=-1, keepdim=True)).detach()
    pre = (e - 2 * (e * w).sum(-1, keepdim=True) * w
           + 2 * (e * u.detach()).sum(-1, keepdim=True) * qn)
    out = pre * (nq / (ne + eps)).detach()
    return torch.autograd.grad(out, e, grad)[0]


def test_reconstruction_vjp_matches_the_author_single_rotation():
    model, x = _model_and_inputs()
    with torch.no_grad():
        encoded = model.encoder(x)
        quantized = model.rq(encoded)[0]
    grad = torch.randn_like(quantized)
    candidate, decoder_input, e_cap = _decoder_input_vjp(model, x, grad)
    assert torch.allclose(decoder_input, quantized, atol=TOLERANCE)
    reference = _author_vjp(e_cap, quantized, grad)
    # The real 32-d path reaches |VJP| ~ 45 with the cumulative Q scale, so the
    # 1e-6 operator tolerance is applied relatively to that magnitude.  The
    # evidence script additionally proves the same path in float64 (8.4e-15).
    error = float((candidate - reference).abs().max())
    limit = TOLERANCE * max(1.0, float(reference.abs().max()))
    assert error <= limit, f"reconstruction VJP error {error:.3e} > {limit:.3e}"


def test_old_parallel_term_is_nonzero_and_differs_from_the_reference():
    """The removed term was not a no-op: keep the deviation reproducible."""
    model, x = _model_and_inputs(seed=19)
    with torch.no_grad():
        encoded = model.encoder(x)
        quantized = model.rq(encoded)[0]
    grad = torch.randn_like(quantized)
    reference = _author_vjp(encoded, quantized, grad)

    e_old = encoded.detach().clone().requires_grad_(True)
    q_graph = model.rq(e_old)[0]
    old_input = (RotationSTE.apply(e_old, q_graph.detach())
                 + (q_graph - q_graph.detach()))
    old_vjp = torch.autograd.grad(old_input, e_old, grad)[0]

    e_chain = encoded.detach().clone().requires_grad_(True)
    chain = torch.autograd.grad(model.rq(e_chain)[0], e_chain, grad)[0]
    chain_max = float(chain.abs().max())
    deviation = float((old_vjp - reference).abs().max())
    assert chain_max > 0.0
    assert deviation > 1e-5, "the old parallel term must be visible"
    assert torch.allclose(old_vjp, reference + chain, atol=1e-5)


def test_decoder_forward_and_sid_are_the_hard_cumulative_q():
    model, x = _model_and_inputs(seed=23)
    with torch.no_grad():
        encoded = model.encoder(x)
        quantized, _, _, tokens = model.rq(encoded)
        reconstructed = model(x)[0]
    assert torch.allclose(reconstructed, model.decoder(quantized), atol=TOLERANCE)
    assert torch.equal(model.get_indices(x), tokens)


def test_reconstruction_sends_no_gradient_to_codebooks_and_vq_parts_are_unchanged():
    model, x = _model_and_inputs(seed=29)
    codebooks = [layer.get_code_embs() for layer in model.rq.vq_layers]
    reconstructed, parts_full, _, tokens_full = model(x)
    codebook_grads = torch.autograd.grad(reconstructed.sum(), codebooks, allow_unused=True)
    for grad in codebook_grads:
        assert grad is None or float(grad.abs().sum()) == 0.0

    with torch.no_grad():
        encoded = model.encoder(x)
    parts_rq = model.rq(encoded)[1]
    tokens_rq = model.rq(encoded)[3]
    for (c_full, k_full), (c_rq, k_rq) in zip(parts_full, parts_rq):
        assert torch.allclose(c_full, c_rq, atol=TOLERANCE)
        assert torch.allclose(k_full, k_rq, atol=TOLERANCE)
    assert torch.equal(tokens_full, tokens_rq)
