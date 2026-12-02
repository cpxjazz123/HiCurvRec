"""Gradient routing and the zero-weight switch on a real RQVAE instance."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in TREE.parents if (p / "tools/research/stage2/contract.py").is_file())
sys.path.insert(0, str(TREE))
import hop2diff as H  # noqa: E402
from model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16), codebook_dim=8,
        dropout=0.0, beta=0.25, vq_type="vq", ema_decay=0.99, fix_code_embs=False,
        sk_epsilon=-1.0, sk_iters=-1,
    )


def _diffusion():
    torch.manual_seed(3)
    embeddings = torch.randn(9922, 8)
    return H.TwoHopDiffusion(ROOT, embeddings, torch.device("cpu")), embeddings


def test_encoder_and_first_codebook_receive_gradients():
    model = RQVAE(_config(), in_dim=8)
    diffusion, _ = _diffusion()
    anchors = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    loss, stats = diffusion.loss(model, anchors, weight=0.2)
    assert torch.isfinite(loss)
    assert stats["twohop_valid_rows"] > 0
    loss.backward()
    encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert encoder_grads and any(float(g.abs().sum()) > 0 for g in encoder_grads)
    first = model.rq.vq_layers[0].get_code_embs().grad
    assert first is not None and torch.isfinite(first).all() and float(first.abs().sum()) > 0
    for level in (1, 2):
        other = model.rq.vq_layers[level].get_code_embs().grad
        assert other is None or float(other.abs().sum()) == 0.0


def test_weight_zero_leaves_public_path_unchanged():
    model = RQVAE(_config(), in_dim=8)
    diffusion, embeddings = _diffusion()
    batch = embeddings[[0, 1, 2, 3]]
    before = model(batch)
    loss, stats = diffusion.loss(model, torch.tensor([0, 1, 2, 3]), weight=0.0)
    after = model(batch)
    assert float(loss) == 0.0 and stats["twohop_valid_rows"] == 0
    for left, right in zip(before, after):
        if torch.is_tensor(left):
            assert torch.equal(left, right)
    assert all(p.grad is None for p in model.parameters())
