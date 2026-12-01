"""Issue #384: signed diffusion-difference target and two readouts."""
from __future__ import annotations
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcoord as G
from model import RQVAE


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)


def _model(seed=0, n=6):
    torch.manual_seed(seed)
    model = RQVAE(_cfg(), in_dim=8)
    x = torch.randn(n, 8)
    _, _, _, _, quantized = model(x, return_quantized=True)
    return model, quantized


def test_diff_matrix_known_entry():
    edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]
    rows, cols, data = [], [], []
    for a, b, w in edges:
        rows += [a, b]; cols += [b, a]; data += [w, w]
    from scipy import sparse
    a = sparse.csr_matrix((data, (rows, cols)), shape=(4, 4))
    s, _, _ = G.diffusion_matrix(a)
    w = (s @ s - s).toarray()
    np.fill_diagonal(w, 0.0)
    assert w[0, 0] == 0.0
    assert abs(float(w[0, 1]) + 0.7071067811865476) < 1e-12
    assert abs(float(w[0, 2]) - 0.3535533905932738) < 1e-12


def test_diff_target_is_loaded_and_recomputable():
    target = G.GraphTarget(Path(__file__).resolve().parents[3] / "results/research/issue384/diff_coords.npz")
    assert target.coords.shape == (9922, 16)
    assert target.coverage == 0.9990929248135456
    valid = target.valid
    assert np.allclose(target.coords[valid], (target.raw[valid] - target.mu) / target.sd, atol=1e-5)


def test_swapping_diff_target_only_changes_that_loss():
    _, quantized = _model(seed=2)
    final_head = G.build_readout(8, 4)
    diff_head = G.build_readout(8, 2)
    tf = torch.randn(6, 4); td = torch.randn(6, 2)
    valid = torch.tensor([True, True, True, False, True, False])
    fb = G.graph_coordinate_loss(final_head, quantized, tf, valid)
    db = G.graph_coordinate_loss(diff_head, quantized, td, valid)
    td2 = td.clone(); td2[0] += 1.0
    fa = G.graph_coordinate_loss(final_head, quantized, tf, valid)
    da = G.graph_coordinate_loss(diff_head, quantized, td2, valid)
    assert torch.equal(fb, fa)
    assert not torch.equal(db, da)


def test_both_heads_and_encoder_receive_gradients():
    _, quantized = _model(seed=3)
    final_head = G.build_readout(8, 4)
    diff_head = G.build_readout(8, 2)
    valid = torch.ones(6, dtype=torch.bool)
    loss = G.graph_coordinate_loss(final_head, quantized, torch.randn(6, 4), valid)
    loss = loss + G.graph_coordinate_loss(diff_head, quantized, torch.randn(6, 2), valid)
    loss.backward()
    for head in (final_head, diff_head):
        assert head.weight.grad is not None
        assert torch.isfinite(head.weight.grad).all()
        assert float(head.weight.grad.abs().sum()) > 0.0


def test_zero_weight_is_zero():
    _, quantized = _model(seed=4)
    head = G.build_readout(8, 2)
    loss = G.graph_coordinate_loss(head, quantized, torch.randn(6, 2),
                                   torch.ones(6, dtype=torch.bool), weight=0.0)
    assert float(loss.detach()) == 0.0
