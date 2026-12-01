"""Issue #395: standard DRQ-VAE - continuous reconstruction, offline residual K-means."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path("stage2_RQ-VAE/TIGER_2018_drq2_rq")
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402
from drqk import residual_kmeans_refit  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                           codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)


def test_continuous_reconstruction_trains_encoder_and_decoder_only():
    torch.manual_seed(0)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(32, 64)
    recon = model.decoder(model.encoder(x))
    loss, recon_loss = model.compute_loss(x, recon, torch.zeros(()))
    loss.backward()
    enc = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    dec = [p.grad for p in model.decoder.parameters() if p.grad is not None]
    assert enc and torch.cat([g.abs().flatten() for g in enc]).sum() > 0
    assert dec and torch.cat([g.abs().flatten() for g in dec]).sum() > 0
    # The quantiser never entered the training graph.
    assert all(p.grad is None for layer in model.rq.vq_layers for p in layer.parameters())


def test_offline_refit_uses_the_full_frozen_representation():
    torch.manual_seed(1)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(200, 64)
    before = {p: p.detach().clone() for p in model.encoder.parameters()}
    report = residual_kmeans_refit(model, x, seed=42)
    assert len(report["levels"]) == 3
    for p in model.encoder.parameters():
        assert p.grad is None
        assert torch.equal(p, before[p])
    with torch.no_grad():
        z = model.encoder(x)
        _, _, _, idx = model.rq(z)
    assert idx.shape == (200, 3)
    assert idx[:, 0].unique().shape[0] > 1


def test_reload_keeps_the_sid():
    torch.manual_seed(2)
    model = RQVAE(_cfg(), in_dim=64)
    x = torch.randn(50, 64)
    residual_kmeans_refit(model, x, seed=42)
    with torch.no_grad():
        _, _, _, idx = model.rq(model.encoder(x))
    clone = RQVAE(_cfg(), in_dim=64)
    clone.load_state_dict(model.state_dict())
    with torch.no_grad():
        _, _, _, idx2 = clone.rq(clone.encoder(x))
    assert torch.equal(idx, idx2)
