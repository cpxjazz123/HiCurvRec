"""Issue #453: the paper R3-VAE normalized-dot scoring."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_r3n_rq")
sys.path.insert(0, str(TREE))
from model.r3n import R3NVQLayer, R3NRQLayer, EPS  # noqa: E402


def test_scores_are_the_normalized_dot_product():
    torch.manual_seed(0)
    layer = R3NVQLayer(16, 8)
    e = torch.randn(4, 8)
    scores = layer.scores(e)
    codes = layer.get_code_embs()
    manual = (e @ codes.t()) / (e.norm(dim=-1, keepdim=True) * codes.norm(dim=-1).unsqueeze(0))
    assert torch.allclose(scores, manual, atol=1e-5)


def test_topk_raw_weights_and_argmax_sid():
    torch.manual_seed(0)
    layer = R3NVQLayer(16, 8)
    e = torch.randn(5, 8)
    q, parts, _, idx = layer(e)
    s = layer.scores(e)
    w = torch.softmax(s, dim=-1)
    top = torch.topk(w, min(layer.TOP_K, 16), dim=-1)
    expected = (layer.get_code_embs()[top.indices] * top.values.unsqueeze(-1)).sum(1)
    assert torch.allclose(q, expected, atol=1e-6)
    assert torch.equal(idx, s.argmax(-1))
    assert (top.values.sum(-1) < 1.0).all()  # the Top-K raw weights are not renormalised


def test_reconstruction_gradient_flows_without_ste():
    torch.manual_seed(0)
    layer = R3NVQLayer(16, 8)
    e = torch.randn(4, 8, requires_grad=True)
    q = layer(e)[0]
    q.sum().backward()
    assert e.grad is not None and e.grad.abs().sum() > 0


def test_reference_projection_and_residual_stack():
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_dim=8, codebook_size=16, beta=0.25, codebook_num=3)
    rq = R3NRQLayer(config, levels=3)
    x = torch.randn(4, 8)
    q, parts, _, tokens = rq(x)
    assert tokens.shape == (4, 3)
    assert len(parts) == 3
    alpha = (x @ rq.ref) / rq.ref.pow(2).sum().clamp_min(EPS)
    e0 = x - alpha.unsqueeze(-1) * rq.ref
    assert torch.allclose(rq._project(x), e0, atol=1e-6)
