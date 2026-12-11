"""Issue #495: de-chorded 4-ring motif target and coordinate readout wiring."""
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
import graphm4 as GM4  # noqa: E402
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


def test_a_pure_four_ring_keeps_only_the_opposite_pairs():
    square = _cycle(4)
    motif = GM4.square_motif_adjacency(square).toarray()
    assert motif[0, 2] == 2.0 and motif[1, 3] == 2.0
    assert motif[0, 1] == 0.0 and motif[0, 3] == 0.0


def test_a_pure_five_ring_has_no_four_ring_motif():
    assert GM4.square_motif_adjacency(_cycle(5)).nnz == 0


def test_a_forest_and_k4_have_no_de_chorded_four_ring():
    tree = _undirected([(0, 1), (1, 2), (2, 3), (3, 4)], 5)
    assert GM4.square_motif_adjacency(tree).nnz == 0
    complete = _undirected([(u, v) for u in range(4) for v in range(u + 1, 4)], 4)
    assert GM4.square_motif_adjacency(complete).nnz == 0


def test_direct_edges_never_survive_even_with_two_common_neighbours():
    graph = _undirected([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)], 4)
    motif = GM4.square_motif_adjacency(graph).toarray()
    assert motif[0, 2] == 0.0
    assert motif[1, 3] == 2.0


def test_the_sparse_motif_agrees_with_the_brute_force_reference():
    import graphm4_reference as R
    rng = np.random.default_rng(17)
    for n in (7, 11):
        mask = np.tril(rng.random((n, n)) < 0.35, -1)
        mask = mask + mask.T
        edges = [(int(u), int(v)) for u, v in zip(*np.nonzero(np.triu(mask, 1)))]
        graph = _undirected(edges, n)
        matrix = GM4.square_motif_adjacency(graph).toarray()
        expected = np.asarray(R.square_motif(edges, n), dtype=float)
        assert np.array_equal(matrix, expected)
        degree = np.asarray(GM4.motif_matrix(graph)[2], dtype=np.int64)
        assert np.array_equal(degree, np.asarray(R.motif_degree(edges, n)))


def test_the_real_target_is_hash_bound_and_masks_167_nodes():
    stats = json.loads((ROOT / "results/research/issue495/graphm4_stats.json").read_text())
    path = ROOT / stats["target_path"]
    assert GC._sha256(path) == stats["target_sha256"] == GM4.TARGET_SHA256
    target = GC.GraphTarget(path)
    assert int(target.valid.sum()) == stats["valid_nodes"] == 9755
    assert int((~target.valid).sum()) == stats["masked_nodes"] == 167
    assert np.all(target.coords[~target.valid] == 0.0)


def test_zero_weight_is_the_baseline_path():
    torch.manual_seed(2)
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
    torch.manual_seed(4)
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
    torch.manual_seed(6)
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
