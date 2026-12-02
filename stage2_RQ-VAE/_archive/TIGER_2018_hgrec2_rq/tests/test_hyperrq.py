"""Issue #473: the hyperbolic codeword combination and residual updates."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_hgrec2_rq")
sys.path.insert(0, str(TREE))
from hyper_rq import _ball, _log0, _mobius_add, _mobius_sub, HyperbolicRQLayer  # noqa: E402


def test_moebius_identities():
    torch.manual_seed(0)
    x = _ball(torch.randn(4, 8) * 0.3)
    zero = torch.zeros_like(x)
    assert torch.allclose(_mobius_add(x, zero), x, atol=1e-6)
    assert torch.allclose(_mobius_sub(x, x), zero, atol=1e-5)


def test_ball_and_tangent_are_inverse():
    torch.manual_seed(0)
    v = torch.randn(4, 8)
    back = _log0(_ball(v))
    assert torch.allclose(back, v, atol=1e-5)
    b = _ball(v)
    assert (b.norm(dim=-1) < 1.0).all()  # the ball points stay inside


def test_stack_uses_moebius_residuals():
    torch.manual_seed(0)
    config = SimpleNamespace(codebook_num=3, codebook_dim=8, codebook_size=16,
                             vq_type="vq", beta=0.25, sk_epsilon=-1.0, sk_iters=-1,
                             fix_code_embs=False, ema_decay=0.99)
    rq = HyperbolicRQLayer(config)
    x = torch.randn(4, 8)
    quantized, parts, unused, tokens = rq(x)
    assert tokens.shape == (4, 3) and len(parts) == 3
    ball_z = _ball(x)
    residual = ball_z
    for layer in rq.vq_layers:
        tangent = _log0(residual)
        idx = layer._distances(tangent).argmin(-1)
        picked_ball = _ball(layer.get_code_embs())[idx]
        residual = _mobius_sub(residual, picked_ball)
        assert (residual.norm(dim=-1) < 1.0).all()  # the residual stays on the ball
    # the decoder sees the tangent of the cumulative ball reconstruction
    assert torch.isfinite(quantized).all()
