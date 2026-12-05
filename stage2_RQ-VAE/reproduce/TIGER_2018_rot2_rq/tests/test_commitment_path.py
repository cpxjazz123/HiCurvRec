"""Issue #649: the layer-2+ commitment gradient reaches the encoder directly.

The reconstruction path is the admitted #632 scaled hybrid, unchanged.  For
levels 2 and later, the commitment term must use the numerically identical hard
residual but with gradient `d residual / d e = I`, i.e. `e - sg(sum previous
hard codes)`, instead of travelling through the previous layers' RotationSTE
(`I - J_rotation`).  The current level's target code stays stop-gradient and no
commitment gradient reaches the codebooks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model.model import RQVAE  # noqa: E402
from model.rot import RotationSTE  # noqa: E402
from train_config import load_train_config  # noqa: E402
import train_rqvae as entry  # noqa: E402


def _model_and_batch(seed: int = 0):
    torch.manual_seed(seed)
    config = load_train_config(TREE / "config/train_config.json")
    model = RQVAE(entry._tokenizer_config(), in_dim=768)
    model.eval()
    return model, torch.randn(6, 768)


def _decoder_input_vjp(model, x, g):
    captured = {}
    h_enc = model.encoder.register_forward_hook(
        lambda module, inputs, output: captured.setdefault("e", output))
    h_dec = model.decoder.register_forward_pre_hook(
        lambda module, inputs: captured.setdefault("d", inputs[0]))
    try:
        model(x)
    finally:
        h_enc.remove()
        h_dec.remove()
    return torch.autograd.grad(captured["d"], captured["e"], g)[0], captured["e"]


def _codes(model, e):
    with torch.no_grad():
        tokens = model.rq(e)[3]
        codes = [model.rq.vq_layers[i].embed_code(tokens[:, i]).detach()
                 for i in range(tokens.shape[1])]
    return tokens, codes


def test_forward_values_and_sid_are_identical_to_the_control():
    model, x = _model_and_batch()
    with torch.no_grad():
        e = model.encoder(x)
        model.rq.commitment_direct = True
        direct = model.rq(e)
        model.rq.commitment_direct = False
        control = model.rq(e)
        model.rq.commitment_direct = True
    assert torch.equal(direct[3], control[3])
    for (dc, dk), (cc, ck) in zip(direct[1], control[1]):
        assert torch.allclose(dc, cc, atol=1e-6)
        assert torch.allclose(dk, ck, atol=1e-6)


def test_decoder_value_is_q_and_reconstruction_vjp_is_the_632_parallel_sum():
    model, x = _model_and_batch(seed=3)
    with torch.no_grad():
        e = model.encoder(x)
        q = model.rq(e)[0]
        captured = {}
        hook = model.decoder.register_forward_pre_hook(
            lambda module, inputs: captured.setdefault("d", inputs[0]))
        try:
            model(x)
        finally:
            hook.remove()
        assert torch.allclose(captured["d"], q, atol=1e-6)
    g = torch.randn_like(q)
    candidate, e_cap = _decoder_input_vjp(model, x, g)
    e_chain = e_cap.detach().clone().requires_grad_(True)
    chain = torch.autograd.grad(model.rq(e_chain)[0], e_chain, g)[0]
    e_rot = e_cap.detach().clone().requires_grad_(True)
    rot = torch.autograd.grad(RotationSTE.apply(e_rot, q.detach()), e_rot, g)[0]
    reference = rot + chain
    assert torch.allclose(candidate, reference, atol=1e-5), (
        (candidate - reference).abs().max().item())


def test_layer2_commitment_gradient_uses_the_direct_residual():
    model, x = _model_and_batch(seed=5)
    with torch.no_grad():
        e0 = model.encoder(x)
        tokens, codes = _codes(model, e0)
    e = e0.detach().clone().requires_grad_(True)
    model.rq.commitment_direct = True
    parts = model.rq(e)[1]
    commit = sum(p[0] for p in parts[1:])  # levels 2 and 3
    grad = torch.autograd.grad(commit, e)[0]
    n = e.numel()
    expected = torch.zeros_like(e)
    previous = codes[0]
    for level in range(1, len(parts)):
        expected = expected + 2.0 * (e.detach() - previous - codes[level]) / n
        previous = previous + codes[level]
    assert torch.allclose(grad, expected, atol=1e-6), (
        (grad - expected).abs().max().item())


def test_control_flag_restores_the_previous_path_and_it_differs():
    model, x = _model_and_batch(seed=7)
    with torch.no_grad():
        e0 = model.encoder(x)
        tokens, codes = _codes(model, e0)
    def grad_for(flag):
        e = e0.detach().clone().requires_grad_(True)
        model.rq.commitment_direct = flag
        parts = model.rq(e)[1]
        return torch.autograd.grad(sum(p[0] for p in parts[1:]), e)[0]
    direct = grad_for(True)
    control = grad_for(False)
    model.rq.commitment_direct = True
    n = e0.numel()
    expected = torch.zeros_like(e0)
    previous = codes[0]
    for level in range(1, len(codes)):
        expected = expected + 2.0 * (e0.detach() - previous - codes[level]) / n
        previous = previous + codes[level]
    assert torch.allclose(direct, expected, atol=1e-6)
    assert not torch.allclose(control, expected, atol=1e-5)


def test_commitment_sends_no_gradient_to_the_codebooks():
    model, x = _model_and_batch(seed=9)
    with torch.no_grad():
        e0 = model.encoder(x)
    e = e0.detach().clone().requires_grad_(True)
    model.rq.commitment_direct = True
    parts = model.rq(e)[1]
    sum(p[0] for p in parts[1:]).backward()
    for layer in model.rq.vq_layers:
        grad = layer.get_code_embs().grad
        assert grad is None or float(grad.abs().sum()) == 0.0
