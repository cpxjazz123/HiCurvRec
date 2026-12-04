"""Issue #501: induced open-wedge (P3) motif target and readout wiring."""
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
import graphwedge as GW  # noqa: E402
from model import RQVAE  # noqa: E402


def _undirected(edges, n):
    rows = [u for u, v in edges] + [v for u, v in edges]
    cols = [v for u, v in edges] + [u for u, v in edges]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _cube():
    edges = []
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if i < j:
                edges.append((i, j))
    return edges


def _config(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_a_complete_clique_has_no_open_wedge():
    edges = [(u, v) for u in range(4) for v in range(u + 1, 4)]
    graph = _undirected(edges, 4)
    assert GW.wedge_adjacency(graph).nnz == 0


def test_a_triangle_free_cubic_graph_keeps_every_edge_at_weight_four():
    graph = _undirected(_cube(), 8)
    dense = GW.wedge_adjacency(graph).toarray()
    assert dense.sum() == 96.0  # 12 edges x 4 x 2 directions
    assert np.all(dense[graph.toarray() > 0] == 4.0)
    assert np.count_nonzero(dense) == 24  # both directions
    _, _, _, g, degree = GW.motif_matrix(graph)
    assert np.all(degree > 0)
    assert np.isfinite(g.toarray()).all()
    coords = GW.build_arrays(graph, np.arange(8, dtype=np.int64), seed=42, rank=3)["coords"]
    assert np.all(np.std(coords, axis=0) > 0.0)


def test_an_isolated_edge_and_a_closed_triangle_response():
    single = _undirected([(0, 1)], 2)
    assert GW.wedge_adjacency(single).nnz == 0
    triangle = _undirected([(0, 1), (1, 2), (2, 0)], 3)
    assert GW.wedge_adjacency(triangle).nnz == 0


def test_the_real_target_is_hash_bound_and_masks_nine_nodes():
    stats = json.loads((ROOT / "results/research/issue501/graphwedge_stats.json").read_text())
    path = ROOT / stats["target_path"]
    assert GC._sha256(path) == stats["target_sha256"] == GW.TARGET_SHA256
    target = GW.WedgeTarget(path)
    assert int(target.valid.sum()) == stats["valid_nodes"] == 9913
    assert int((~target.valid).sum()) == stats["masked_nodes"] == 9
    assert np.all(target.coords[~target.valid] == 0.0)
    assert stats["wedge_edges"] == 115364 and stats["wedge_share_of_edges"] == 1.0


def test_zero_weight_is_the_baseline_path():
    torch.manual_seed(3)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 4)
    x = torch.randn(6, 8)
    recon, quant, _, _, quantized = model(x, return_quantized=True)
    base, _ = model.compute_loss(x, recon, quant)
    zero = GC.graph_coordinate_loss(head, quantized, torch.randn(6, 4),
                                    torch.zeros(6, dtype=torch.bool), weight=0.0)
    (base + zero).backward()
    assert float(zero.detach()) == 0.0
    assert any(name.startswith("encoder.") and float(p.grad.abs().sum()) > 0.0
               for name, p in model.named_parameters() if p.grad is not None)


def test_the_coordinate_gradient_reaches_the_encoder():
    torch.manual_seed(5)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 2)
    x = torch.randn(8, 8)
    _, _, _, _, quantized = model(x, return_quantized=True)
    loss = GC.graph_coordinate_loss(head, quantized, torch.zeros(8, 2),
                                    torch.ones(8, dtype=torch.bool), weight=1.0)
    loss.backward()
    grads = {name: float(p.grad.abs().sum()) for name, p in model.named_parameters()
             if p.grad is not None}
    assert any(name.startswith("encoder.") and value > 0.0 for name, value in grads.items())


def test_checkpoint_reload_reproduces_the_audit(tmp_path):
    torch.manual_seed(7)
    model = RQVAE(_config(), in_dim=8)
    head = GC.build_readout(8, 2)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(10, 8)
    target = torch.randn(10, 2)
    valid = torch.ones(10, dtype=torch.bool)
    for _ in range(2):
        _, quant, _, _, quantized = model(x, return_quantized=True)
        loss = GC.graph_coordinate_loss(head, quantized, target, valid)
        opt.zero_grad()
        loss.backward()
        opt.step()
    path = tmp_path / "m.pth"
    torch.save({"state_dict": model.state_dict()}, path)
    with torch.no_grad():
        expected = float(GC.graph_coordinate_loss(head, model(x, return_quantized=True)[4],
                                                  target, valid))
    clone = RQVAE(_config(), in_dim=8)
    clone.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])
    with torch.no_grad():
        actual = float(GC.graph_coordinate_loss(head, clone(x, return_quantized=True)[4],
                                                target, valid))
    assert abs(actual - expected) < 1e-6
