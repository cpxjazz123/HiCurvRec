import sys
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import orthogeospec as O
import graphcoord as G
from model import RQVAE

def test_orthogonal_projection_is_strict_and_masked():
    rng = np.random.default_rng(0)
    spec = rng.normal(size=(80, 32))
    raw = rng.normal(size=(80, 32))
    valid = np.ones(80, dtype=bool); valid[:5] = False
    y, meta = O.orthogonal_manifold_residual(raw, spec, valid)
    u = spec[valid, :16]
    assert np.abs(u.T @ y[valid]).max() / valid.sum() < 1e-5
    assert 0.0 <= meta["eta_orth"] <= 1.0
    assert np.all(y[~valid] == 0.0)

def test_dual_head_routes_live_gradient_to_encoder():
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8,8,8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)
    model = RQVAE(cfg, in_dim=8)
    _, _, _, _, q = model(torch.randn(6, 8), return_quantized=True)
    head = G.build_readout(8, 32); head_orth = G.build_readout(8, 32)
    y = torch.randn(6, 32); valid = torch.ones(6, dtype=torch.bool)
    loss = G.graph_coordinate_loss(head_orth, q, y, valid, weight=1.0)
    loss.backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.norm() > 0 for p in head_orth.parameters())
    assert all(p.grad is None or p.grad.norm() == 0 for p in head.parameters())

def test_zero_curvature_disables_manifold_gate():
    kappa, lam = O.gating(np.zeros(4), 0.7)
    assert kappa == 0.0 and lam == 0.0
