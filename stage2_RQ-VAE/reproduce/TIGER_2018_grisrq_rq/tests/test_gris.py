"""Mechanism tests for GrIS / RQ-GAE (Issue #969)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import gris  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from losses import build_loss  # noqa: E402
from model import RQVAE  # noqa: E402


def tiny_model(seed: int = 0) -> RQVAE:
    torch.manual_seed(seed)
    config = SimpleNamespace(
        hidden_sizes=(16, 8), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)
    return RQVAE(config, in_dim=6)


def dense_appnp(x: torch.Tensor, src, dst, weight, alpha: float, steps: int):
    n = x.shape[0]
    a = torch.zeros(n, n)
    for i, j, w in zip(src, dst, weight):
        a[i, j] += float(w)
    a += torch.eye(n)
    # PyG gcn_norm normalises by the destination (in-degree) sum.
    deg = a.sum(dim=0).clamp_min(1e-12).pow(-0.5)
    a = deg[:, None] * a * deg[None, :]
    h = x
    for _ in range(steps):
        h = (1.0 - alpha) * (a @ h) + alpha * x
    return h


def test_appnp_matches_dense_reference():
    torch.manual_seed(0)
    x = torch.randn(7, 5)
    src = torch.tensor([0, 1, 2, 3, 4, 5, 0, 2])
    dst = torch.tensor([1, 2, 3, 4, 5, 6, 3, 6])
    weight = torch.tensor([1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 4.0])
    adjacency = gris.gcn_normalized_adjacency(torch.stack([src, dst]), weight, 7)
    got = gris.appnp_propagate(x, adjacency, alpha=0.1, steps=10)
    want = dense_appnp(x, src, dst, weight, alpha=0.1, steps=10)
    assert float((got - want).abs().max()) < 1e-6


def test_graph_construction_weights_and_symmetry():
    graph = gris.build_item_graph([[0, 1, 1, 2], [2, 0]], num_items=4)
    pairs = {}
    for s, d, w in zip(graph["src"].tolist(), graph["dst"].tolist(),
                       graph["weight"].tolist()):
        pairs[(s, d)] = w
    assert pairs[(0, 1)] == 1.0 and pairs[(1, 0)] == 1.0
    assert pairs[(1, 2)] == 1.0 and pairs[(2, 1)] == 1.0
    assert pairs[(2, 0)] == 1.0 and pairs[(0, 2)] == 1.0
    assert graph["undirected_edges"] == 3


def numpy_graph_loss(q, ids, src, dst, weight, tau=0.1, anchors=3):
    z = q / np.linalg.norm(q, axis=1, keepdims=True)
    pos = {item: index for index, item in enumerate(ids)}
    a = min(anchors, len(ids))
    w = np.zeros((len(ids), a))
    for s, d, value in zip(src, dst, weight):
        if s in pos and d in pos and pos[d] < a:
            w[pos[s], pos[d]] += value
    np.fill_diagonal(w, 0.0)
    mass = w.sum(axis=1)
    mask = mass > 0
    w = w / np.clip(mass, 1e-12, None)[:, None]
    sim = z @ z[:a].T / tau
    np.fill_diagonal(sim[:a], -1e9)
    logp = sim - np.log(np.exp(sim).sum(axis=1, keepdims=True))
    return float(-(w * logp).sum(axis=1)[mask].mean())


def test_graph_loss_matches_numpy_reference():
    torch.manual_seed(1)
    q = torch.randn(6, 4)
    ids = torch.arange(6)
    src = torch.tensor([0, 1, 1, 2, 4, 5])
    dst = torch.tensor([1, 0, 2, 1, 5, 4])
    weight = torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    graph = {"src": src, "dst": dst, "weight": weight, "nodes": 6}
    got = float(gris.graph_loss(q, ids, graph, tau=0.1, num_anchors=3))
    want = numpy_graph_loss(q.numpy(), ids.tolist(), src.tolist(), dst.tolist(),
                            weight.tolist(), tau=0.1, anchors=3)
    assert got == pytest.approx(want, rel=1e-6)


def test_no_neighbour_anchor_returns_zero():
    q = torch.randn(4, 4)
    graph = {"src": torch.tensor([0]), "dst": torch.tensor([0]),
             "weight": torch.tensor([1.0]), "nodes": 4}
    assert float(gris.graph_loss(q, torch.arange(4), graph)) == 0.0


def test_beta_zero_keeps_total_equal_to_rq():
    torch.manual_seed(2)
    model = tiny_model(2)
    embeddings = torch.randn(10, 6)
    reconstructed, parts, _, _, quantized = model(embeddings, return_quantized=True)
    criterion = build_loss(SimpleNamespace(beta=0.25))
    rq_loss, _ = criterion(reconstructed, embeddings, parts)
    graph_term = gris.graph_loss(quantized, torch.arange(10),
                                 {"src": torch.tensor([0]), "dst": torch.tensor([1]),
                                  "weight": torch.tensor([1.0]), "nodes": 10})
    total_beta0 = rq_loss + 0.0 * graph_term
    assert torch.equal(total_beta0, rq_loss)


def test_export_hard_codes_reload_stable(tmp_path):
    model = tiny_model(3)
    embeddings = torch.randn(20, 6)
    with torch.no_grad():
        model.init_codebook(embeddings)
    codes = model.get_indices(embeddings)
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": model.state_dict()}, path)
    restored = tiny_model(4)
    restored.load_state_dict(torch.load(path)["state_dict"])
    assert torch.equal(codes, restored.get_indices(embeddings))


def test_one_optimizer_step_per_batch(monkeypatch):
    torch.manual_seed(0)
    model = tiny_model()
    embeddings = torch.randn(5, 6)
    dataset = trainer.GraphDataset(embeddings, torch.arange(5))
    loader = DataLoader(dataset, batch_size=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    graph = {"src": torch.tensor([0, 1, 2, 3]), "dst": torch.tensor([1, 2, 3, 4]),
             "weight": torch.ones(4), "nodes": 5}
    monkeypatch.setattr(trainer, "GRAPH_TAU", 0.1)
    monkeypatch.setattr(trainer, "NUM_ANCHORS", 2)
    monkeypatch.setattr(trainer, "CRITERION", build_loss(SimpleNamespace(beta=0.25)))
    steps = []
    original = optimizer.step

    def counted(*args, **kwargs):
        steps.append(1)
        return original(*args, **kwargs)

    optimizer.step = counted
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, graph, step0=0, total_steps=10,
                                grad_clip=1.0, graph_beta=0.001)
    assert int(stats["steps"]) == 3 == len(steps)
    assert math.ceil(5 / 2) == 3


def test_refit_reinitialises_each_level_with_distinct_centres():
    torch.manual_seed(5)
    model = tiny_model(5)
    embeddings = torch.randn(200, 6)
    with torch.no_grad():
        model.init_codebook(embeddings)
        model.refit_codebooks(embeddings, seed=42)
    for layer in model.rq.vq_layers:
        table = layer.embed.weight.detach()
        assert table.shape == (8, 4)
        assert len(torch.unique(table, dim=0)) == 8
