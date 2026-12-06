"""Independent equation checks for HyperVQ (paper arXiv:2403.13015, Eqs. 1--9).

The reference functions below are written separately from ``model/hypervq.py``
from the paper's scalar formulas.  The numerical comparison fixes the Gumbel
noise tensor, so the forward values and the gradients of ``a_k``, ``r_k`` and
the encoder input are reproducible.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

from model.hypervq import (  # noqa: E402
    HyperVQLayer,
    exp_map_zero,
    safe_project,
    unidirectional_mlr_logits,
)
from model.layers import RQLayer  # noqa: E402

C = 1.0
TAU = 1.0
BETA = 0.25


def _norm(v):
    return torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def ref_exp0(v):
    n = _norm(v)
    scale = torch.where(n > 1e-8, torch.tanh(math.sqrt(C) * n) / (math.sqrt(C) * n),
                        torch.ones_like(n))
    return v * scale


def ref_log0(y):
    n = _norm(y)
    scale = torch.where(n > 1e-8,
                        torch.atanh((math.sqrt(C) * n).clamp(max=1 - 1e-7))
                        / (math.sqrt(C) * n), torch.ones_like(n))
    return y * scale


def ref_mobius(x, y):
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    den = 1 + 2 * C * xy + C * C * x2 * y2
    num = (1 + 2 * C * xy + C * y2) * x + (1 - C * x2) * y
    return num / den.clamp_min(1e-8)


def ref_logits(z_h, a, r):
    norm_a = _norm(a).clamp_min(1e-8)
    unit = a / norm_a
    q = ref_exp0(r.unsqueeze(-1) * unit)
    shifted = ref_mobius(-q.unsqueeze(0), z_h.unsqueeze(1))
    dot = (shifted * unit).sum(-1)
    den = (1 - C * (shifted * shifted).sum(-1)).clamp_min(1e-8) * norm_a.squeeze(-1)
    distance = torch.asinh(2 * math.sqrt(C) * dot.abs() / den) / math.sqrt(C)
    return torch.sign(dot) * norm_a.squeeze(-1) * distance


def ref_layer(x, a, r, noise):
    z_h = ref_exp0(x)
    z_h = torch.where(_norm(z_h) > (1 - 1e-5) / math.sqrt(C),
                      z_h / _norm(z_h) * ((1 - 1e-5) / math.sqrt(C)), z_h)
    logits = ref_logits(z_h, a, r)
    probs = F.softmax((logits + noise) / TAU, dim=-1)
    idx = probs.argmax(-1)
    hard = F.one_hot(idx, logits.shape[-1]).to(probs.dtype)
    weights = hard - probs.detach() + probs
    vectors = r.unsqueeze(-1) * (a / _norm(a).clamp_min(1e-8))
    z_q = weights @ vectors
    commitment = ((x - z_q.detach()) ** 2).mean()
    codebook = ((z_q - x.detach()) ** 2).mean()
    return z_q, commitment, codebook, idx


def _fixed_layer(k=5, d=8, seed=17):
    layer = HyperVQLayer(k, d, beta=BETA)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer.a.copy_(torch.randn(k, d, generator=generator))
        layer.a.copy_(layer.a / _norm(layer.a).clamp_min(1e-8))
        layer.r.copy_(torch.randn(k, generator=generator) * 0.4)
    return layer


def test_poincare_known_hyperplane_distance():
    z = torch.tensor([[0.3, 0.0], [-0.4, 0.0]], dtype=torch.float64)
    a = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    r = torch.zeros(1, dtype=torch.float64)
    got = unidirectional_mlr_logits(z, a, r, C)
    expected = torch.tensor(
        [[2.0 * math.atanh(0.3)], [-2.0 * math.atanh(0.4)]], dtype=torch.float64
    )
    assert torch.allclose(got, expected, atol=1e-12, rtol=0)


def test_representative_point_is_on_hyperplane():
    z = torch.tensor([[0.37, -0.2, 0.11]], dtype=torch.float64)
    a = torch.tensor([[1.0, -0.4, 0.7]], dtype=torch.float64)
    r = torch.tensor([0.25], dtype=torch.float64)
    unit = a / _norm(a)
    q = ref_exp0(r.unsqueeze(-1) * unit)
    got = unidirectional_mlr_logits(q, a, r, C)
    assert abs(float(got)) < 1e-12


def test_safe_projection_and_exp_log_inverse():
    x = torch.tensor([[100.0, -3.0], [0.2, 0.1]], dtype=torch.float64)
    projected = safe_project(exp_map_zero(x, C), C)
    limit = (1 - 1e-5) / math.sqrt(C)
    assert float(_norm(projected).max()) <= limit + 1e-12
    inside = torch.tensor([[0.2, -0.3]], dtype=torch.float64)
    assert torch.allclose(ref_log0(exp_map_zero(inside, C)), inside, atol=1e-12)


def test_mlr_forward_and_gradients_with_fixed_gumbel_noise():
    torch.manual_seed(3)
    layer = _fixed_layer()
    layer.train()
    x = torch.randn(6, layer.dim, generator=torch.Generator().manual_seed(5))
    x.requires_grad_(True)
    noise = torch.randn(6, layer.n_embed, generator=torch.Generator().manual_seed(7))
    projection = torch.randn(6, layer.dim, generator=torch.Generator().manual_seed(9))

    out, parts, _, idx = layer(x, gumbel_noise=noise)
    total = parts[1] + BETA * parts[0] + (out * projection).sum()
    grads = torch.autograd.grad(total, [x, layer.a, layer.r], retain_graph=True)

    x_ref = x.detach().clone().requires_grad_(True)
    a_ref = layer.a.detach().clone().requires_grad_(True)
    r_ref = layer.r.detach().clone().requires_grad_(True)
    z_ref, commit_ref, code_ref, idx_ref = ref_layer(x_ref, a_ref, r_ref, noise)
    total_ref = code_ref + BETA * commit_ref + (z_ref * projection).sum()
    grads_ref = torch.autograd.grad(total_ref, [x_ref, a_ref, r_ref])

    assert torch.equal(idx, idx_ref)
    assert torch.allclose(out, z_ref, atol=1e-9)
    for got, want in zip(grads, grads_ref):
        assert torch.allclose(got, want, atol=1e-8, rtol=1e-7), (
            torch.max(torch.abs(got - want)).item()
        )


def test_three_level_residual_loop_matches_reference():
    torch.manual_seed(11)
    config = SimpleNamespace(codebook_num=3, codebook_size=[5, 5, 5], codebook_dim=8,
                             vq_type="hypervq", beta=BETA, sk_epsilon=0.003,
                             sk_iters=50)
    rq = RQLayer(config)
    rq.eval()
    x = torch.randn(4, 8)
    with torch.no_grad():
        quantized, _, _, tokens = rq(x)
        residual = x
        accumulated = torch.zeros_like(x)
        ref_tokens = []
        for level in range(3):
            layer = rq.vq_layers[level]
            z, _, _, idx = ref_layer(residual, layer.a, layer.r,
                                     torch.zeros(x.shape[0], layer.n_embed))
            residual = residual - z
            accumulated = accumulated + z
            ref_tokens.append(idx)
    assert torch.allclose(quantized, accumulated, atol=1e-9)
    assert torch.equal(tokens, torch.stack(ref_tokens, dim=-1))
    assert torch.allclose(residual, x - accumulated, atol=1e-9)


def test_three_level_training_gradients_reach_all_hyperplanes():
    torch.manual_seed(13)
    config = SimpleNamespace(codebook_num=3, codebook_size=[4, 4, 4], codebook_dim=8,
                             vq_type="hypervq", beta=BETA, sk_epsilon=0.003,
                             sk_iters=50)
    rq = RQLayer(config)
    rq.train()
    x = torch.randn(5, 8)
    quantized, parts, _, tokens = rq(x)
    loss = quantized.pow(2).mean()
    for commitment, codebook in parts:
        loss = loss + codebook + BETA * commitment
    loss.backward()
    for layer in rq.vq_layers:
        assert layer.a.grad is not None and float(layer.a.grad.norm()) > 0
        assert layer.r.grad is not None and float(layer.r.grad.norm()) > 0
    assert tokens.shape == (5, 3)
    assert torch.isfinite(loss)


def test_init_codebook_reconstructs_each_centre_with_eq9():
    torch.manual_seed(19)
    layer = HyperVQLayer(4, 6)
    x = torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
    ])
    residual = layer.init_codebook(x, x.device)
    vectors = layer.code_vectors()
    distances = torch.cdist(x, vectors)
    nearest = distances.argmin(dim=1)
    assert torch.allclose(vectors[nearest], x, atol=1e-6)
    assert torch.allclose(residual, x - vectors[nearest], atol=1e-6)
