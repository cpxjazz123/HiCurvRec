"""Issue #488: triangle-motif adjacency target and coordinate readout wiring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphm3 as GM3  # noqa: E402
from model import RQVAE  # noqa: E402
from types import SimpleNamespace  # noqa: E402


def _undirected(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _cycle(n: int):
    return _undirected([(i, (i + 1) % n) for i in range(n)], n)


def _config(dim=8, size=(8, 8, 8)):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=size,
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_a_forest_has_a_zero_triangle_adjacency():
    tree = _undirected([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6)
    tri = GM3.triangle_adjacency(tree)
    assert tri.nnz == 0
    _, g, degree = GM3.motif_matrix(tree)
    assert np.all(degree == 0) and g.nnz == 0


def test_a_pure_four_ring_has_no_triangle_edges():
    square = _cycle(4)
    assert GM3.triangle_adjacency(square).nnz == 0
    _, _, degree = GM3.motif_matrix(square)
    assert np.all(degree == 0)


def test_k4_every_edge_carries_two_common_neighbours():
    complete = _undirected([(u, v) for u in range(4) for v in range(u + 1, 4)], 4)
    tri = GM3.triangle_adjacency(complete).toarray()
    assert np.allclose(tri, 2.0 * (np.ones((4, 4)) - np.eye(4)))
    assert GM3.histogram(complete)["triangles"] == 4


def test_one_triangle_plus_a_tail_masks_the_tail_rows():
    graph = _undirected([(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)], 6)
    _, _, degree = GM3.motif_matrix(graph)
    assert np.array_equal(degree > 0, np.array([True, True, True, False, False, False]))
    payload = GM3.build_arrays(graph, np.arange(6), seed=7, rank=3)
    assert np.array_equal(payload["valid"].astype(bool),
                          np.array([True, True, True, False, False, False]))
    assert np.all(payload["coords"][~payload["valid"].astype(bool)] == 0.0)
    assert payload["coords"].shape == (6, 3)


def test_the_real_target_is_hash_bound_and_masks_motif_less_nodes():
    stats = json.loads((ROOT / "results/research/issue488/graphm3_stats.json").read_text())
    path = ROOT / stats["target_path"]
    assert GC._sha256(path) == stats["target_sha256"] == GM3.TARGET_SHA256
    target = GC.GraphTarget(path)
    assert int(target.valid.sum()) == stats["motif_valid"]
    assert int((~target.valid).sum()) == stats["motif_masked"]
    assert np.all(target.coords[~target.valid] == 0.0)


def test_the_zero_weight_readout_is_the_baseline_path():
    torch.manual_seed(3)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 4)
    x = torch.randn(6, 8)
    recon, quant, _, _, quantized = model(x, return_quantized=True)
    base_loss, _ = model.compute_loss(x, recon, quant)
    target = torch.randn(6, 4)
    valid = torch.zeros(6, dtype=torch.bool)
    zero = GC.graph_coordinate_loss(head, quantized, target, valid, weight=0.0)
    total = base_loss + zero
    total.backward()
    assert float(zero.detach()) == 0.0
    assert head.weight.grad is None or float(head.weight.grad.abs().sum()) == 0.0
    assert any(name.startswith("encoder.") and float(p.grad.abs().sum()) > 0.0
               for name, p in model.named_parameters() if p.grad is not None)


def test_the_coordinate_gradient_reaches_the_encoder_and_the_cumulative_vector():
    torch.manual_seed(5)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 2)
    x = torch.randn(8, 8)
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    assert quantized.requires_grad and quantized.shape == (8, 8)
    base, _ = model.compute_loss(x, reconstructed, quant)
    coord = GC.graph_coordinate_loss(head, quantized, torch.zeros(8, 2),
                                     torch.ones(8, dtype=torch.bool), weight=1.0)
    (base + coord).backward()
    grads = {name: float(p.grad.abs().sum()) for name, p in model.named_parameters()
             if p.grad is not None}
    assert any(name.startswith("encoder.") and value > 0.0 for name, value in grads.items())
    assert any(name.startswith("rq.vq_layers.0") for name in grads)


def test_checkpoint_reload_reproduces_the_coordinate_audit(tmp_path):
    torch.manual_seed(9)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 2)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(12, 8)
    target = torch.randn(12, 2)
    valid = torch.ones(12, dtype=torch.bool)
    for _ in range(2):
        _, quant, _, _, quantized = model(x, return_quantized=True)
        loss = GC.graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    path = tmp_path / "rqvae.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": 2}, path)
    with torch.no_grad():
        expected = GC.graph_coordinate_loss(head, model(x, return_quantized=True)[4],
                                            target, valid, weight=1.0)
    reloaded = RQVAE(_config(), in_dim=8)
    payload = torch.load(path, map_location="cpu")
    reloaded.load_state_dict(payload["state_dict"])
    with torch.no_grad():
        actual = GC.graph_coordinate_loss(head, reloaded(x, return_quantized=True)[4],
                                          target, valid, weight=1.0)
    assert abs(float(actual) - float(expected)) < 1e-6


def test_the_sparse_motif_matrix_agrees_with_a_brute_force_reference():
    import graphm3_reference as R
    rng = np.random.default_rng(13)
    for n in (7, 11, 19):
        mask = rng.random((n, n)) < 0.3
        mask = np.tril(mask, -1)
        mask = mask + mask.T
        edges = [(int(u), int(v)) for u, v in zip(*np.nonzero(np.triu(mask, 1)))]
        graph = _undirected(edges, n)
        matrix = GM3.triangle_adjacency(graph).toarray()
        expected = np.asarray(R.triangle_adjacency(edges, n), dtype=float)
        assert np.array_equal(matrix, expected)
        degree = np.asarray(GM3.motif_matrix(graph)[2], dtype=np.int64)
        assert np.array_equal(degree, np.asarray(R.motif_degree(edges, n)))
        assert GM3.histogram(graph)["triangles"] == R.triangle_count(edges, n)


def test_removing_the_triangle_filter_is_caught_by_the_four_ring_control():
    square = _cycle(4)
    two_hop = (GM3.binary_adjacency(square) @ GM3.binary_adjacency(square)).tocsr()
    two_hop.setdiag(0.0)
    assert two_hop.nnz > 0  # A^2 alone is non-zero on a 4-ring ...
    assert GM3.triangle_adjacency(square).nnz == 0  # ... but A^2 . A is not


def test_dropping_the_adjacency_factor_is_caught_by_the_weight_of_a_non_edge():
    path = _undirected([(0, 1), (1, 2)], 3)
    two_hop = (GM3.binary_adjacency(path) @ GM3.binary_adjacency(path)).toarray()
    assert two_hop[0, 2] > 0  # a 2-hop pair is not an edge
    assert GM3.triangle_adjacency(path).toarray()[0, 2] == 0


def test_standardising_before_masking_is_caught_by_the_zero_rows():
    graph = _undirected([(0, 1), (1, 2), (0, 2), (2, 3)], 5)
    payload = GM3.build_arrays(graph, np.arange(5), seed=3, rank=2)
    invalid = ~payload["valid"].astype(bool)
    valid = payload["valid"].astype(bool)
    assert invalid.any()
    assert np.all(payload["coords"][invalid] == 0.0)
    assert np.allclose(payload["mu"], payload["raw"][valid].mean(axis=0), atol=1e-6)
    assert np.allclose(payload["sd"], payload["raw"][valid].std(axis=0), atol=1e-6)
