"""Issue #717: R3 Eq. (5) mixes only the K largest softmax weights.

The full-codebook softmax supplies the denominator and every original weight.
The K selected codewords are mixed with those original weights; a codeword
outside the top K contributes only through the softmax denominator.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import r3  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg(layers=1, size=5):
    return SimpleNamespace(hidden_sizes=(4,), codebook_num=layers,
                           codebook_size=tuple([size] * layers), codebook_dim=2,
                           dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99,
                           fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def _codes():
    return torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, -1.0],
                         [0.0, 1.0], [-1.0, 1.0]], dtype=torch.float32)


def _reference_mix(weights, codes, k=4):
    k = min(int(k), int(codes.shape[0]))
    top_w, top_i = torch.topk(weights, k, dim=-1)
    return (top_w.unsqueeze(-1) * codes[top_i]).sum(dim=1)


def _reference(model, z):
    """Independent Eq. (3)-(5) recursion; no candidate quantizer call."""
    residual = z - ((z * model.rq.ref).sum(-1, keepdim=True)
                    / model.rq.ref.pow(2).sum()) * model.rq.ref.unsqueeze(0)
    cumulative = z - residual
    tokens = []
    for layer in model.rq.vq_layers:
        codes = layer.get_code_embs()
        scores = F.normalize(residual, dim=-1) @ F.normalize(codes, dim=-1).t()
        weights = torch.softmax(scores, dim=-1)
        picked = _reference_mix(weights, codes, r3.TOP_K)
        tokens.append(weights.argmax(-1))
        cumulative = cumulative + picked
        residual = residual - picked
    return cumulative, torch.stack(tokens, -1), residual


def test_five_code_counterexample_and_real_get_indices():
    model = RQVAE(_cfg(1, 5), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    model.rq.vq_layers[0].embed.weight.data.copy_(_codes())
    z = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    reference, ref_tokens, _ = _reference(model, z)
    codes = model.rq.vq_layers[0].get_code_embs().detach()
    scores = F.normalize(z, dim=-1) @ F.normalize(codes, dim=-1).t()
    weights = torch.softmax(scores, dim=-1)
    old = weights @ codes
    assert int(torch.argmin(weights)) == 4
    assert not torch.allclose(cumulative, old, atol=1e-7)
    assert torch.allclose(cumulative, reference, atol=1e-7)
    assert torch.equal(tokens, ref_tokens)
    assert torch.equal(model.get_indices(z), ref_tokens)


def test_three_layers_use_topk_weights_and_keep_hard_sid():
    torch.manual_seed(1)
    model = RQVAE(_cfg(3, 5), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    for layer in model.rq.vq_layers:
        layer.embed.weight.data.copy_(_codes())
    z = torch.tensor([[1.0, 0.0], [0.2, 0.8]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    reference, ref_tokens, _ = _reference(model, z)
    assert torch.allclose(cumulative, reference, atol=1e-7)
    assert torch.equal(tokens, ref_tokens)
    assert torch.equal(model.get_indices(z), ref_tokens)


def test_gradients_match_independent_topk_mix():
    torch.manual_seed(2)
    model = RQVAE(_cfg(1, 5), in_dim=2)
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    model.rq.vq_layers[0].embed.weight.data.copy_(_codes())
    z = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    upstream = torch.tensor([[0.3, -0.7]], dtype=torch.float32)
    cumulative, _, _, _ = model.rq(z)
    (cumulative * upstream).sum().backward()
    candidate_ref_grad = model.rq.ref.grad.clone()
    candidate_code_grad = model.rq.vq_layers[0].embed.weight.grad.clone()

    reference = RQVAE(_cfg(1, 5), in_dim=2)
    reference.encoder = nn.Identity()
    reference.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    reference.rq.vq_layers[0].embed.weight.data.copy_(_codes())
    ref_cumulative, _, _ = _reference(reference, z)
    (ref_cumulative * upstream).sum().backward()
    assert torch.allclose(candidate_ref_grad, reference.rq.ref.grad, atol=1e-6)
    assert torch.allclose(candidate_code_grad,
                          reference.rq.vq_layers[0].embed.weight.grad, atol=1e-6)
    # The fifth row is outside K=4: it has no direct vector term, but still
    # receives the denominator gradient.
    assert candidate_code_grad[4].abs().sum() > 0


def test_k_equals_codebook_is_the_degenerate_full_mix():
    torch.manual_seed(3)
    model = RQVAE(_cfg(1, 3), in_dim=2).eval()
    model.encoder = nn.Identity()
    model.rq.ref.data.copy_(torch.tensor([0.0, 1.0]))
    model.rq.vq_layers[0].embed.weight.data.copy_(_codes()[:3])
    z = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    cumulative, _, _, tokens = model.rq(z)
    reference, ref_tokens, _ = _reference(model, z)
    assert torch.allclose(cumulative, reference, atol=1e-7)
    assert torch.equal(tokens, ref_tokens)


def test_reload_reproduces_hard_sid():
    torch.manual_seed(4)
    model = RQVAE(_cfg(3, 5), in_dim=2).eval()
    model.encoder = nn.Identity()
    z = torch.tensor([[1.0, 0.0], [0.2, 0.8]], dtype=torch.float32)
    tokens = model.get_indices(z)
    clone = RQVAE(_cfg(3, 5), in_dim=2).eval()
    clone.encoder = nn.Identity()
    clone.load_state_dict(model.state_dict())
    assert torch.equal(clone.get_indices(z), tokens)
