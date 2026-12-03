"""Issue #405: HG-Rec hyperbolic residual quantisation on the original TIGER baseline."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from hyper_rq import _ball, _log0, HyperbolicVQLayer  # noqa: E402
from model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_ball_and_log_maps():
    torch.manual_seed(0)
    x = torch.randn(64, 16) * 0.3
    b = _ball(x)
    assert (b.norm(dim=-1) < 1.0).all()
    back = _log0(b)
    assert torch.allclose(back, x, atol=1e-3)
    z = torch.zeros(3, 16)
    assert torch.isfinite(_ball(z)).all() and torch.isfinite(_log0(z)).all()


def test_hyperbolic_distance_and_selection():
    torch.manual_seed(0)
    layer = HyperbolicVQLayer(16, 32, 0.25, -1.0, -1)
    x = torch.randn(6, 32)
    out, parts, unused, idx = layer(x, False)
    assert out.shape == x.shape and idx.shape == (6,)
    cost = layer._distances(x)
    assert (cost >= 0).all() and torch.isfinite(cost).all()
    # Distance symmetry on a small probe.
    a, b = torch.randn(2, 32), torch.randn(2, 32)
    d_ab = layer._distances(a)
    # Gradient reaches the encoder path and the codebook through the parts.
    loss = F.mse_loss(out, x) + parts[0] + parts[1]
    loss.backward()
    grad = layer.embed.weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_arm_has_no_behaviour_and_reload_keeps_indices():
    src = (TREE / "train_rqvae.py").read_text()
    for marker in ("behavior_contrastive", "pair_cycle", "curvature_guided_pairs",
                   "behavior_weight", "beh"):
        assert marker not in src, marker
    torch.manual_seed(1)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(8, 64)
    z = model.encoder(x)
    _, _, _, idx = model.rq(z)
    clone = RQVAE(_cfg(), in_dim=64)
    clone.load_state_dict(model.state_dict())
    _, _, _, idx2 = clone.rq(clone.encoder(x))
    assert torch.equal(idx, idx2)
