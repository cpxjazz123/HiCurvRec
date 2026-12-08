import sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import staged_orthogeospec as O
import graphcoord as G
from model import RQVAE

def test_full_32d_orthogonality_and_schedule():
    rng = np.random.default_rng(0)
    spec, raw = rng.normal(size=(80,32)), rng.normal(size=(80,32))
    valid = np.ones(80, dtype=bool); valid[:5] = False
    y, meta = O.orthogonal_manifold_residual(raw, spec, valid)
    assert meta["orth_max_corr_32"] < 1e-12
    assert 0.0 <= meta["eta_orth_32"] <= 1.0
    assert np.all(y[~valid] == 0.0)
    assert O.orth_weight(750, .02, .5)[0] == 0.0
    assert abs(O.orth_weight(875, .02, .5)[0] - .005) < 1e-12
    assert abs(O.orth_weight(1000, .02, .5)[0] - .01) < 1e-12

def test_dual_head_live_gradient():
    cfg = SimpleNamespace(hidden_sizes=(8,16), codebook_num=3, codebook_size=(8,8,8),
                          codebook_dim=8, dropout=0.0, beta=.25, vq_type='vq',
                          ema_decay=.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)
    model = RQVAE(cfg, in_dim=8)
    _,_,_,_,q = model(torch.randn(6,8), return_quantized=True)
    head, head_orth = G.build_readout(8,32), G.build_readout(8,32)
    loss = G.graph_coordinate_loss(head_orth, q, torch.randn(6,32), torch.ones(6,dtype=torch.bool), weight=1.0)
    loss.backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.norm() > 0 for p in head_orth.parameters())
    assert all(p.grad is None or p.grad.norm() == 0 for p in head.parameters())

def test_zero_curvature_gate():
    assert O.gating(np.zeros(4), .7) == (0.0, 0.0)
