"""Issue #503: joint triangle + open-wedge motif target and readout wiring."""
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
import graphm3w as GM  # noqa: E402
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


def _dumbbell():
    return [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)]


def _config(dim=8):
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_a_complete_clique_is_carried_by_the_triangle_operator_only():
    edges = [(u, v) for u in range(4) for v in range(u + 1, 4)]
    graph = _undirected(edges, 4)
    assert GM.wedge_adjacency(graph).nnz == 0
    assert GM.triangle_adjacency(graph).nnz == 12  # 6 edges x 2 directions
    s, s_tri, s_wed, _, degree = GM.motif_matrix(graph)
    assert s_wed.nnz == 0
    assert np.allclose((s - 0.5 * s_tri).toarray(), 0.0)
    assert np.all(degree > 0)


def test_a_triangle_free_cubic_graph_is_carried_by_the_wedge_operator_only():
    graph = _undirected(_cube(), 8)
    assert GM.triangle_adjacency(graph).nnz == 0
    assert np.all(GM.wedge_adjacency(graph).toarray()[graph.toarray() > 0] == 4.0)
    s, s_tri, s_wed, _, degree = GM.motif_matrix(graph)
    assert s_tri.nnz == 0
    assert np.allclose((s - 0.5 * s_wed).toarray(), 0.0)
    assert np.all(degree > 0)


def test_a_dumbbell_mixes_both_operators_and_differs_from_each_single_one():
    graph = _undirected(_dumbbell(), 6)
    a_tri = GM.triangle_adjacency(graph).toarray()
    a_wed = GM.wedge_adjacency(graph).toarray()
    assert a_tri[2, 3] == 0.0 and a_tri[0, 1] == 1.0
    assert a_wed[2, 3] == 4.0 and a_wed[0, 1] == 0.0
    s, s_tri, s_wed, g, degree = GM.motif_matrix(graph)
    assert np.all(degree > 0)
    assert not np.allclose(s.toarray(), s_tri.toarray())
    assert not np.allclose(s.toarray(), s_wed.toarray())
    coords = GM.build_arrays(graph, np.arange(6, dtype=np.int64), seed=42, rank=3)["coords"]
    assert np.all(np.std(coords, axis=0) > 0.0)


def test_an_isolated_edge_has_no_joint_response():
    single = _undirected([(0, 1)], 2)
    assert GM.triangle_adjacency(single).nnz == 0
    assert GM.wedge_adjacency(single).nnz == 0
    assert GM.motif_matrix(single)[3].nnz == 0


def test_the_real_target_is_hash_bound_and_covers_all_real_edges():
    stats = json.loads((ROOT / "results/research/issue503/graphm3w_stats.json").read_text())
    path = ROOT / stats["target_path"]
    assert GC._sha256(path) == stats["target_sha256"] == GM.TARGET_SHA256
    target = GM.M3WTarget(path)
    assert int(target.valid.sum()) == stats["valid_nodes"] == 9913
    assert int((~target.valid).sum()) == stats["masked_nodes"] == 9
    assert np.all(target.coords[~target.valid] == 0.0)
    assert stats["triangle_edges"] == 73447
    assert stats["wedge_edges"] == 115364
    assert stats["union_edges"] == 115364 and stats["union_share_of_edges"] == 1.0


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
