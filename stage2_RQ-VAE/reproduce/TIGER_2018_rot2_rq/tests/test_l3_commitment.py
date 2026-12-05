"""Issue #667: L3 commitment uses the true residual recursion.

The author's commitment term is ``MSE(r_l, sg(q_l))`` on the local latent that
enters the quantiser.  In the RQ stack that local latent is the actual residual
``r_{l+1} = r_l - quant_l``; the removed #652 branch rewrote L3 as
``MSE(e - sg(q0) - sg(q1), sg(q2))`` on the encoder output, which changes the
encoder VJP.  These tests pin the true-recursion path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
import train_rqvae as entry  # noqa: E402

TOLERANCE = 1e-6


def _model_and_encoded(seed: int = 31):
    torch.manual_seed(seed)
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    x = torch.randn(8, 768)
    with torch.no_grad():
        encoded = model.encoder(x)
    return model, encoded


def _nearest_code(layer, latent):
    with torch.no_grad():
        index = torch.cdist(latent.detach(), layer.get_code_embs()).argmin(-1)
        return F.embedding(index, layer.get_code_embs())


def _true_recursion_vjp(model, encoded, stop_level):
    """VJP of MSE(r_stop, sg(q_stop)) along r_{l+1} = r_l - RotationSTE(r_l, q_l)."""
    e = encoded.detach().clone().requires_grad_(True)
    residual = e
    for level, layer in enumerate(model.rq.vq_layers):
        code = _nearest_code(layer, residual)
        if level == stop_level:
            loss = F.mse_loss(residual, code.detach())
            return torch.autograd.grad(loss, e)[0]
        residual = residual - RotationSTE.apply(residual, code.detach())
    raise AssertionError(f"level {stop_level} outside the RQ stack")


def _commitment_vjps(model, encoded):
    e = encoded.detach().clone().requires_grad_(True)
    parts = model.rq(e)[1]
    return [torch.autograd.grad(commit, e, retain_graph=True)[0]
            for commit, _ in parts]


def _old_l3_special_case_vjp(model, encoded):
    """The removed #652 L3 branch: MSE(e - sg(q0) - sg(q1), sg(q2))."""
    e = encoded.detach().clone().requires_grad_(True)
    residual = encoded.detach()
    codes = []
    for layer in model.rq.vq_layers:
        code = _nearest_code(layer, residual)
        codes.append(code)
        residual = residual - code
    loss = F.mse_loss(e - codes[0] - codes[1], codes[2])
    return torch.autograd.grad(loss, e)[0]


def test_l3_commitment_vjp_matches_the_true_recursion():
    model, encoded = _model_and_encoded()
    reference = _true_recursion_vjp(model, encoded, stop_level=2)
    candidate = _commitment_vjps(model, encoded)[2]
    old = _old_l3_special_case_vjp(model, encoded)
    old_deviation = float((old - reference).abs().max())
    assert old_deviation > TOLERANCE, "the removed L3 special case must be visible"
    error = float((candidate - reference).abs().max())
    assert error <= TOLERANCE, f"L3 commitment VJP error {error:.3e}"


def test_l1_l2_commitment_vjps_match_the_true_recursion():
    model, encoded = _model_and_encoded(seed=37)
    vjps = _commitment_vjps(model, encoded)
    for level in (0, 1):
        reference = _true_recursion_vjp(model, encoded, stop_level=level)
        error = float((vjps[level] - reference).abs().max())
        assert error <= TOLERANCE, f"L{level + 1} commitment VJP error {error:.3e}"


def test_hard_codes_codebook_gradients_and_stop_gradient_hold():
    model, encoded = _model_and_encoded(seed=41)
    layers = list(model.rq.vq_layers)
    codebooks = [layer.get_code_embs() for layer in layers]

    with torch.no_grad():
        residual = encoded
        expected_tokens = []
        for layer in layers:
            index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
            expected_tokens.append(index)
            residual = residual - F.embedding(index, layer.get_code_embs())
        tokens = model.rq(encoded)[3]
    for level, index in enumerate(expected_tokens):
        assert torch.equal(tokens[:, level], index)

    e = encoded.detach().clone().requires_grad_(True)
    parts = model.rq(e)[1]
    commitment = sum(commit for commit, _ in parts)
    codebook = sum(entry for _, entry in parts)
    commitment_grads = torch.autograd.grad(
        commitment, codebooks, allow_unused=True, retain_graph=True)
    for grad in commitment_grads:
        assert grad is None or float(grad.abs().sum()) == 0.0
    candidate_codebook = torch.autograd.grad(codebook, codebooks)

    residual = encoded.detach()
    reference_codebook = 0.0
    for layer in layers:
        with torch.no_grad():
            index = torch.cdist(residual, layer.get_code_embs()).argmin(-1)
        code = F.embedding(index, layer.get_code_embs())
        reference_codebook = reference_codebook + F.mse_loss(code, residual)
        residual = residual - code.detach()
    reference_grads = torch.autograd.grad(reference_codebook, codebooks)
    for candidate_grad, reference_grad in zip(candidate_codebook, reference_grads):
        error = float((candidate_grad - reference_grad).abs().max())
        assert error <= TOLERANCE, f"codebook gradient error {error:.3e}"
