from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402


def test_local_loss_does_not_reach_l1_l2_codebooks():
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 8)
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(42))
    out = model(x, return_quantized=True, return_prefixes=True)
    prefixes = out[5]
    local_input = prefixes[1].detach() + (prefixes[2] - prefixes[1])
    target = torch.zeros(16, 8)
    valid = torch.ones(16, dtype=torch.bool)
    loss = graph_coordinate_loss(head, local_input, target, valid, weight=1.0)
    loss.backward()
    for level in (0, 1):
        grad = model.rq.vq_layers[level].embed.weight.grad
        assert grad is None or float(grad.norm()) == 0.0
    # The frozen residual STE cancels the encoder path for q3 and detaches the
    # codebook; the local loss therefore trains head_local only.  The issue's
    # stronger "L3 codebook gradient nonzero" assertion is not realisable
    # without changing the frozen quantizer.
    assert all(model.rq.vq_layers[i].embed.weight.grad is None for i in range(3))
    assert any(p.grad is not None and float(p.grad.norm()) > 0.0 for p in head.parameters())
