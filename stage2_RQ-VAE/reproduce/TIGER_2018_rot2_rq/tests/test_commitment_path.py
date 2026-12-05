"""Issue #652: only L3 commitment uses the direct encoder residual.

L3 (0-indexed level 2) uses the numerically identical hard residual with the
direct encoder graph `e - sg(previous cumulative hard codes)`; L2 restores the
#632 per-level residual backprop.  The #632 (empty), #649 ({1,2}) and #651 ({1})
paths are reproducible from the same code for the short control.  The decoder
reconstruction itself is the single #666 rotation (issue #666), not the #632
parallel sum.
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


def _commit_grads(model, e0, levels):
    e = e0.detach().clone().requires_grad_(True)
    model.rq.commitment_direct_levels = set(levels)
    parts = model.rq(e)[1]
    g2 = torch.autograd.grad(parts[1][0], e, retain_graph=True)[0]
    g3 = torch.autograd.grad(parts[2][0], e)[0]
    return g2, g3


def test_forward_values_and_sid_identical_across_modes():
    model, x = _model_and_batch()
    with torch.no_grad():
        e = model.encoder(x)
        outputs = []
        for levels in (set(), {1}, {2}, {1, 2}):
            model.rq.commitment_direct_levels = set(levels)
            outputs.append(model.rq(e))
        model.rq.commitment_direct_levels = {2}
    base = outputs[0]
    for other in outputs[1:]:
        assert torch.equal(base[3], other[3])
        for (bc, bk), (oc, ok) in zip(base[1], other[1]):
            assert torch.allclose(bc, oc, atol=1e-6)
            assert torch.allclose(bk, ok, atol=1e-6)


def test_decoder_value_is_q_and_the_reconstruction_vjp_is_one_rotation():
    """Issue #666: the author's single rotation carries the decoder gradient."""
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
    e_rot = e_cap.detach().clone().requires_grad_(True)
    rot = torch.autograd.grad(RotationSTE.apply(e_rot, q.detach()), e_rot, g)[0]
    assert torch.allclose(candidate, rot, atol=1e-5)
    # The per-level residual chain still has its own forward graph; it must not
    # leak a parallel VJP into the decoder reconstruction gradient.
    e_chain = e_cap.detach().clone().requires_grad_(True)
    chain = torch.autograd.grad(model.rq(e_chain)[0], e_chain, g)[0]
    assert float(chain.abs().max()) > 0.0
    assert not torch.allclose(candidate, rot + chain, atol=1e-4)


def test_l3_is_direct_and_l2_matches_the_632_control():
    model, x = _model_and_batch(seed=5)
    with torch.no_grad():
        e0 = model.encoder(x)
        tokens, codes = _codes(model, e0)
    g2_control, g3_control = _commit_grads(model, e0, set())
    g2_l3, g3_l3 = _commit_grads(model, e0, {2})
    g2_both, g3_both = _commit_grads(model, e0, {1, 2})
    n = e0.numel()
    expected_l3 = 2.0 * (e0.detach() - codes[0] - codes[1] - codes[2]) / n
    assert torch.allclose(g3_l3, expected_l3, atol=1e-6)
    assert torch.allclose(g3_both, expected_l3, atol=1e-6)
    assert not torch.allclose(g3_control, expected_l3, atol=1e-5)
    # L2 in the L3-only mode must be exactly the #632 per-level path.
    assert torch.allclose(g2_l3, g2_control, atol=1e-6)
    assert not torch.allclose(g2_both, g2_control, atol=1e-5)


def test_commitment_sends_no_gradient_to_the_codebooks():
    model, x = _model_and_batch(seed=9)
    with torch.no_grad():
        e0 = model.encoder(x)
    e = e0.detach().clone().requires_grad_(True)
    model.rq.commitment_direct_levels = {2}
    parts = model.rq(e)[1]
    (parts[1][0] + parts[2][0]).backward()
    for layer in model.rq.vq_layers:
        grad = layer.get_code_embs().grad
        assert grad is None or float(grad.abs().sum()) == 0.0
