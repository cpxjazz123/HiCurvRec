"""Issue #489: dual-motif hierarchical target and two-depth readout wiring."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import graphcoord as GC  # noqa: E402
import graphhier as GHI  # noqa: E402
from model import RQVAE  # noqa: E402


def _undirected(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _cycle(n: int):
    return _undirected([(i, (i + 1) % n) for i in range(n)], n)


def _config(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_a_forest_has_no_triangle_and_no_square_motif_edges():
    tree = _undirected([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], 6)
    assert GHI.triangle_adjacency(tree).nnz == 0
    assert GHI.square_motif_adjacency(tree).nnz == 0


def test_k4_carries_two_triangles_per_edge_and_no_de_chorded_square():
    complete = _undirected([(u, v) for u in range(4) for v in range(u + 1, 4)], 4)
    tri = GHI.triangle_adjacency(complete).toarray()
    assert np.allclose(tri, 2.0 * (np.ones((4, 4)) - np.eye(4)))
    assert GHI.square_motif_adjacency(complete).nnz == 0


def test_a_pure_four_ring_has_a_square_motif_and_no_triangle():
    square = _cycle(4)
    assert GHI.triangle_adjacency(square).nnz == 0
    motif = GHI.square_motif_adjacency(square).toarray()
    assert motif[0, 2] == 2.0 and motif[1, 3] == 2.0
    assert motif[0, 1] == 0.0 and motif[0, 3] == 0.0


def test_a_pure_five_ring_has_neither_motif():
    five = _cycle(5)
    assert GHI.triangle_adjacency(five).nnz == 0
    assert GHI.square_motif_adjacency(five).nnz == 0


def test_the_square_motif_drops_direct_edges_and_keeps_two_hop_pairs():
    graph = _undirected([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], 4)
    motif = GHI.square_motif_adjacency(graph).toarray()
    assert motif[0, 2] == 0.0  # a direct edge never survives, even with 2 common neighbours
    assert motif[1, 3] == 2.0  # the non-adjacent pair with two common neighbours does


def test_the_real_target_is_hash_bound_and_recomputable():
    stats = json.loads((ROOT / "results/research/issue489/graphhier_stats.json").read_text())
    path = ROOT / stats["target_path"]
    assert GC._sha256(path) == stats["target_sha256"] == GHI.TARGET_SHA256
    target = GHI.HierTarget(path)
    assert int(target.tri_valid.sum()) == stats["tri_valid"]
    assert int(target.sq_valid.sum()) == stats["sq_valid"]
    assert np.all(target.tri_coords[~target.tri_valid] == 0.0)
    assert np.all(target.sq_coords[~target.sq_valid] == 0.0)


def test_the_level_vectors_agree_with_the_public_cumulative_vector():
    torch.manual_seed(21)
    model = RQVAE(_config(), in_dim=8)
    x = torch.randn(10, 8)
    with torch.no_grad():
        recon_a, quant_a, _, tokens_a = model(x)
        recon_b, quant_b, _, tokens_b, quantized, q1, q12 = model(x, return_levels=True)
    assert torch.equal(tokens_a, tokens_b)
    assert torch.allclose(recon_a, recon_b) and torch.allclose(quant_a, quant_b)
    encoded = model.encoder(x)
    residual, acc = encoded, torch.zeros_like(encoded)
    reference = []
    for level, layer in enumerate(model.rq.vq_layers):
        quant, _, _, _ = layer(residual)
        residual = residual - quant
        acc = acc + quant
        if level < 2:
            reference.append(acc.clone())
    assert torch.allclose(q1, reference[0], atol=1e-6)
    assert torch.allclose(q12, reference[1], atol=1e-6)
    assert not torch.allclose(q1, q12)
    assert torch.all(torch.isfinite(q1)) and torch.all(torch.isfinite(q12))


def test_both_heads_backpropagate_into_the_encoder():
    torch.manual_seed(31)
    model = RQVAE(_config(), in_dim=8)
    head_l1 = GC.build_readout(8, 4)
    head_l2 = GC.build_readout(8, 4)
    x = torch.randn(12, 8)
    _, _, _, _, _, q1, q12 = model(x, return_levels=True)
    valid = torch.ones(12, dtype=torch.bool)
    l1 = GC.graph_coordinate_loss(head_l1, q1, torch.zeros(12, 4), valid, weight=1.0)
    l2 = GC.graph_coordinate_loss(head_l2, q12, torch.zeros(12, 4), valid, weight=1.0)
    (l1 + l2).backward()
    encoder = sum(float(p.grad.abs().sum()) for name, p in model.named_parameters()
                  if name.startswith("encoder.") and p.grad is not None)
    assert encoder > 0.0
    assert head_l1.weight.grad is not None and head_l2.weight.grad is not None


def test_the_ramp_is_zero_through_epoch_500_and_reaches_one_percent():
    import train_rqvae as T
    assert T.hier_weight(1) == 0.0 and T.hier_weight(500) == 0.0
    assert abs(T.hier_weight(750) - 0.005) < 1e-12
    assert abs(T.hier_weight(1000) - 0.01) < 1e-12
    assert T.hier_weight(1001) == 0.01


def test_zero_weight_equals_the_base_forward(tmp_path):
    torch.manual_seed(41)
    model = RQVAE(_config(), in_dim=8)
    x = torch.randn(9, 8)
    with torch.no_grad():
        recon_base, quant_base, _, tokens_base = model(x)
        _, quant_loss, _, _, quantized, q1, q12 = model(x, return_levels=True)
    recon_base2 = model.decoder(quantized)
    assert torch.equal(tokens_base, model.get_indices(x))
    assert torch.allclose(recon_base, recon_base2) and torch.allclose(quant_base, quant_loss)
    path = tmp_path / "q.pth"
    torch.save({"state_dict": model.state_dict()}, path)
    clone = RQVAE(_config(), in_dim=8)
    clone.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    with torch.no_grad():
        assert torch.allclose(clone.decoder(quantized), recon_base2)


def test_checkpoint_reload_reproduces_both_audits(tmp_path):
    torch.manual_seed(51)
    model = RQVAE(_config(), in_dim=8)
    head_l1 = GC.build_readout(8, 2)
    head_l2 = GC.build_readout(8, 2)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head_l1.parameters())
                            + list(head_l2.parameters()), lr=1e-3)
    x = torch.randn(14, 8)
    target = torch.zeros(14, 2)
    valid = torch.ones(14, dtype=torch.bool)
    for _ in range(2):
        _, q, _, _, _, q1, q12 = model(x, return_levels=True)
        loss = GC.graph_coordinate_loss(head_l1, q1, target, valid) \
            + GC.graph_coordinate_loss(head_l2, q12, target, valid)
        opt.zero_grad()
        loss.backward()
        opt.step()
    path = tmp_path / "m.pth"
    torch.save({"state_dict": model.state_dict()}, path)
    with torch.no_grad():
        _, _, _, _, _, q1, q12 = model(x, return_levels=True)
        expected = (float(GC.graph_coordinate_loss(head_l1, q1, target, valid)),
                    float(GC.graph_coordinate_loss(head_l2, q12, target, valid)))
    clone = RQVAE(_config(), in_dim=8)
    clone.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    with torch.no_grad():
        _, _, _, _, _, q1, q12 = clone(x, return_levels=True)
        actual = (float(GC.graph_coordinate_loss(head_l1, q1, target, valid)),
                  float(GC.graph_coordinate_loss(head_l2, q12, target, valid)))
    assert max(abs(a - b) for a, b in zip(actual, expected)) < 1e-6
