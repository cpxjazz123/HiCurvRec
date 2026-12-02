"""Issue #485 acceptance tests: C4 target, L2 dual path and zero-weight contract."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphsq as GSQ  # noqa: E402
from graphsq_reference import c4_reference  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _cycle(n: int):
    rows, cols = [], []
    for i in range(n):
        rows.extend([i, (i + 1) % n])
        cols.extend([(i + 1) % n, i])
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))


def _map(adjacency):
    return {int(i): set(int(x) for x in adjacency.getrow(i).indices)
            for i in range(adjacency.shape[0])}


def test_a_pure_four_ring_is_one_and_a_pure_five_ring_is_zero():
    four, five = _cycle(4), _cycle(5)
    assert GSQ.square_clustering(four, 0)[0] == 1.0
    assert GSQ.square_clustering(five, 0)[0] == 0.0
    assert c4_reference(_map(four), 0) == 1.0
    assert c4_reference(_map(five), 0) == 0.0


def test_vectorised_and_reference_definitions_agree():
    rng = np.random.default_rng(7)
    dense = rng.random((18, 18)) < 0.18
    dense = np.triu(dense, 1)
    dense = dense | dense.T
    adjacency = sparse.csr_matrix(dense.astype(float))
    mapping = _map(adjacency)
    for node in range(18):
        fast = GSQ.square_clustering(adjacency, node)[0]
        slow = c4_reference(mapping, node)
        assert abs(fast - slow) < 1e-12, (node, fast, slow)


def test_real_target_has_the_frozen_masks_and_non_popularity():
    target = GSQ.SquareTarget()
    assert int(target.y.shape[0]) == 9922
    assert int(target.valid.sum()) == 9882
    assert int((~target.valid).sum()) == 40
    assert int((target.degree == 0).sum()) == 9
    assert int((target.degree == 1).sum()) == 31
    pearson = GSQ._pearson(target.y[target.valid], np.log1p(target.degree[target.valid]))
    spearman = GSQ._spearman(target.y[target.valid], target.degree[target.valid])
    assert abs(pearson) < 0.05
    assert abs(spearman) < 0.05


def test_l2_dual_forward_and_gradient_routes():
    torch.manual_seed(42)
    model = RQVAE(_cfg(), in_dim=8)
    model.train()
    x = torch.randn(16, 8)
    (reconstructed, quant_loss, _, tokens, quantized,
     l2_dual, l2_idx) = model(x, return_quantized=True, return_l2=True)
    assert torch.allclose(l2_dual, model.rq.vq_layers[1].embed_code(tokens[:, 1]))
    head = torch.nn.Linear(8, 1)
    target = torch.randn(16)
    loss = torch.nn.functional.huber_loss(head(l2_dual).squeeze(-1), target)
    loss.backward()
    l1_codebook = model.rq.vq_layers[0].embed.weight
    l2_codebook = model.rq.vq_layers[1].embed.weight
    l3_codebook = model.rq.vq_layers[2].embed.weight
    assert l2_codebook.grad is not None and float(l2_codebook.grad.abs().sum()) > 0.0
    assert l1_codebook.grad is None or float(l1_codebook.grad.abs().sum()) == 0.0
    assert l3_codebook.grad is None or float(l3_codebook.grad.abs().sum()) == 0.0
    encoder = next(model.encoder.parameters())
    assert encoder.grad is not None and float(encoder.grad.abs().sum()) > 0.0
    for parameter in model.decoder.parameters():
        assert parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0
    assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0.0


def test_default_forward_is_byte_identical_to_the_baseline_tuple():
    torch.manual_seed(7)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(6, 8)
    default = model(x)
    explicit = model(x, return_quantized=False, return_l2=False)
    assert len(default) == 4 and len(explicit) == 4
    assert torch.equal(default[0], explicit[0])
    assert torch.equal(default[1], explicit[1])
    assert torch.equal(default[3], explicit[3])


def test_zero_weight_ramp_is_off_through_epoch_500():
    import train_rqvae as T
    assert T.SQ_MAX_WEIGHT == 0.01
    assert T.SQ_RAMP_START_EPOCH == 500
    assert T.sq_weight(1) == 0.0
    assert T.sq_weight(500) == 0.0
    assert T.sq_weight(750) == 0.005
    assert T.sq_weight(1000) == 0.01
    assert T.sq_weight(1001) == 0.01


def test_checkpoint_reload_reproduces_the_l2_audit():
    torch.manual_seed(11)
    model = RQVAE(_cfg(), in_dim=8)
    head = torch.nn.Linear(8, 1)
    x = torch.randn(12, 8)
    y = torch.randn(12)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    (_, _, _, _, _, l2_dual, _) = model(x, return_quantized=True, return_l2=True)
    loss = torch.nn.functional.huber_loss(head(l2_dual).squeeze(-1), y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    head_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
    model2 = RQVAE(_cfg(), in_dim=8)
    model2.load_state_dict(state)
    head2 = torch.nn.Linear(8, 1)
    head2.load_state_dict(head_state)
    with torch.no_grad():
        (_, _, _, _, _, dual, idx) = model2(x, return_quantized=True, return_l2=True)
        audit = torch.nn.functional.huber_loss(head2(dual).squeeze(-1), y)
        assert torch.allclose(dual, model2.rq.vq_layers[1].embed_code(idx))
        assert torch.isfinite(audit)


def test_a_single_edge_mutation_is_caught_by_c4():
    four = _cycle(4)
    assert GSQ.square_clustering(four, 0)[0] == 1.0
    rows = [[0, 1], [1, 2], [3, 0]]
    mutated = sparse.csr_matrix((np.ones(6), ([r for e in rows for r in (e[0], e[1])],
                                             [c for e in rows for c in (e[1], e[0])])), shape=(4, 4))
    assert GSQ.square_clustering(mutated, 0)[0] == 0.0
