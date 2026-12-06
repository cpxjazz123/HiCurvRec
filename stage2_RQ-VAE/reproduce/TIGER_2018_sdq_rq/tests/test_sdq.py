"""Mechanism tests for the SDQ-VAE reproduction tree (issue #762)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.model import RQVAE  # noqa: E402
from model.sdq import SDQQuantizer, build_knn_graph  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(32, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=8, dropout=0.0, beta=0.25, vq_type="sdq",
        ema_decay=0.99, sk_epsilon=0.003, sk_iters=5)


def test_graph_has_self_loops_and_is_symmetric():
    features = torch.randn(12, 8)
    edge_index, weight = build_knn_graph(features, k=3)
    pairs = set(map(tuple, edge_index.t().tolist()))
    assert all((i, i) in pairs for i in range(12))
    assert all((j, i) in pairs for i, j in pairs)
    assert weight.shape[0] == edge_index.shape[1]


def test_diffusion_solve_and_forward_backward_finite():
    torch.manual_seed(3)
    features = torch.randn(12, 8)
    rq = SDQQuantizer([8, 8, 8], 8, features, beta=0.25,
                      sk_epsilons=[0.0, 0.0, 0.003], sk_iters=5)
    rq.train()
    ids = torch.arange(6)
    z = torch.randn(6, 8, requires_grad=True)
    rq.reset_local_graph(ids)
    kernel = rq.diffusion_kernel(0.0, z)
    assert kernel.shape == z.shape
    assert torch.isfinite(kernel).all()
    solved = rq.solve(z, torch.tensor([0.0, 1.0]))
    assert torch.isfinite(solved).all()
    quantized, loss, unused, tokens = rq(z, ids)
    assert quantized.shape == z.shape
    assert tokens.shape == (6, 3)
    assert torch.isfinite(loss)
    (quantized.square().mean() + loss).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert rq.codebooks[0].weight.grad is not None


def test_model_indices_and_reload():
    torch.manual_seed(5)
    features = torch.randn(12, 16)
    model = RQVAE(_config(), in_dim=16, graph_features=features)
    x = torch.randn(6, 16)
    ids = torch.arange(6)
    model.train()
    _, _, _, tokens = model(x, ids)
    model.eval()
    with torch.no_grad():
        before = model.get_indices(x, ids)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = RQVAE(_config(), in_dim=16, graph_features=features)
    other.load_state_dict(state)
    other.eval()
    with torch.no_grad():
        after = other.get_indices(x, ids)
    assert torch.equal(before, after)
