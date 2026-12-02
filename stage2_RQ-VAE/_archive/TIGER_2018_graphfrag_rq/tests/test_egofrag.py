"""Issue #482 acceptance tests for ego-network fragmentation and L1 dual readout."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import egofrag as EF  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _ring_vs_pairs() -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    # Node 0 is the centre; nodes 1..4 are its neighbours.
    ring = np.array([[0, 1], [0, 2], [0, 3], [0, 4],
                     [1, 2], [2, 3], [3, 4], [4, 1]])
    pairs = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [3, 4]])
    def csr(edges):
        rows = np.r_[edges[:, 0], edges[:, 1]]
        cols = np.r_[edges[:, 1], edges[:, 0]]
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(5, 5))
    return csr(ring), csr(pairs)


def test_same_degree_ring_and_split_neighbourhood_differ():
    ring, pairs = _ring_vs_pairs()
    assert EF.fragmentation(ring, 0)[:2] == (0.0, 4)
    frag, degree, components = EF.fragmentation(pairs, 0)
    assert degree == 4
    assert components == 2
    assert frag == 0.5


def test_degree_one_is_masked_by_fragmentation():
    graph = sparse.csr_matrix(([1.0, 1.0], ([0, 1], [1, 0])), shape=(2, 2))
    assert EF.fragmentation(graph, 0) == (0.0, 1, 0)


def test_real_target_has_frozen_masks_and_non_popularity():
    target = EF.FragTarget()
    assert int(target.y.shape[0]) == 9922
    assert int(target.valid.sum()) == 9882
    assert int((~target.valid).sum()) == 40
    pearson = EF._pearson(target.y[target.valid], np.log1p(target.degree[target.valid]))
    spearman = EF._spearman(target.y[target.valid], target.degree[target.valid])
    assert abs(pearson) < 0.05
    assert abs(spearman) < 0.05


def test_l1_dual_forward_and_gradient_routes():
    torch.manual_seed(42)
    model = RQVAE(_cfg(), in_dim=8)
    model.train()
    x = torch.randn(16, 8)
    reconstructed, quant_loss, _, tokens, quantized, l1_dual, l1_idx = model(
        x, return_quantized=True, return_l1=True)
    assert torch.allclose(l1_dual, model.rq.vq_layers[0].embed_code(l1_idx))
    head = torch.nn.Linear(8, 1)
    target = torch.randn(16, 1)
    loss = torch.nn.functional.huber_loss(head(l1_dual), target)
    loss.backward()
    assert model.rq.vq_layers[0].embed.weight.grad is not None
    assert torch.isfinite(model.rq.vq_layers[0].embed.weight.grad).all()
    assert float(model.rq.vq_layers[0].embed.weight.grad.abs().sum()) > 0
    for parameter in model.decoder.parameters():
        assert parameter.grad is None or float(parameter.grad.abs().sum()) == 0
    for layer in model.rq.vq_layers[1:]:
        assert layer.embed.weight.grad is None or float(layer.embed.weight.grad.abs().sum()) == 0
    assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0


def test_default_forward_is_unchanged():
    torch.manual_seed(7)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(6, 8)
    default = model(x)
    explicit = model(x, return_quantized=False, return_l1=False)
    assert len(default) == 4 and len(explicit) == 4
    assert torch.equal(default[0], explicit[0])
    assert torch.equal(default[1], explicit[1])
    assert torch.equal(default[3], explicit[3])
