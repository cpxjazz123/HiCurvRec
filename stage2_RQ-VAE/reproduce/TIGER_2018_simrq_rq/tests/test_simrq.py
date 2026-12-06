"""Mechanism tests for the SimRQ tree (issue #769)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.layers import RQLayer, SimVQLayer  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(
        hidden_sizes=(32, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=8, dropout=0.0, beta=0.25, vq_type="simrq",
        ema_decay=0.99, sk_epsilon=0.003, sk_iters=5, fix_code_embs=False)


def test_layer_freezes_base_and_uses_bias_projection():
    layer = SimVQLayer(8, 8, beta=0.25)
    assert layer.embed.weight.requires_grad is False
    assert layer.embed_proj.bias is not None
    assert layer.embed_proj.bias.requires_grad is True
    before = layer.embed.weight.detach().clone()
    layer.init_codebook(torch.randn(12, 8), torch.device("cpu"))
    assert torch.equal(before, layer.embed.weight.detach())


def test_layer_loss_and_gradients():
    torch.manual_seed(4)
    layer = SimVQLayer(8, 8, beta=0.25)
    z = torch.randn(10, 8, requires_grad=True)
    q, parts, unused, ids = layer(z)
    assert q.shape == z.shape and ids.shape == (10,)
    loss = q.square().mean() + sum(p[0] + p[1] for p in [parts])
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert layer.embed.weight.grad is None
    assert layer.embed_proj.weight.grad is not None
    assert layer.embed_proj.bias.grad is not None


def test_three_layer_model_and_reload():
    torch.manual_seed(5)
    model = RQVAE(_cfg(), in_dim=16)
    x = torch.randn(9, 16)
    model.train()
    out, parts, _, tokens = model(x)
    assert tokens.shape == (9, 3)
    (out.square().mean() + sum(a + b for a, b in parts)).backward()
    assert model.rq.vq_layers[0].embed.weight.grad is None
    assert model.rq.vq_layers[0].embed_proj.weight.grad is not None
    model.eval()
    with torch.no_grad():
        before = model.get_indices(x)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = RQVAE(_cfg(), in_dim=16)
    other.load_state_dict(state); other.eval()
    with torch.no_grad():
        after = other.get_indices(x)
    assert torch.equal(before, after)
