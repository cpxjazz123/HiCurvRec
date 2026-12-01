"""Issue #403: CoST Eq. (4)/(5) replaces the reconstruction MSE with an in-batch contrastive."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

TREE = Path("stage2_RQ-VAE/TIGER_2018_cost2_rq")
sys.path.insert(0, str(TREE))
from losses import build_loss  # noqa: E402
from losses.cost import cost_contrastive, TEMPERATURE  # noqa: E402
from model import RQVAE  # noqa: E402


def test_fixed_tensor_logits_labels_and_loss():
    torch.manual_seed(0)
    x = torch.randn(5, 16)
    z = torch.randn(5, 16)
    loss = cost_contrastive(z, x)
    logits = F.normalize(x, dim=-1) @ F.normalize(z, dim=-1).t() / TEMPERATURE
    ref = F.cross_entropy(logits, torch.arange(5))
    assert torch.allclose(loss, ref, atol=1e-6)


def test_objective_is_cost_plus_quantisation_without_mse():
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    criterion = build_loss(cfg)
    x = torch.randn(6, 64)
    model = RQVAE(cfg, in_dim=64)
    q, parts, _, _ = model.rq(model.encoder(x))
    total, components = criterion(model.decoder(q), x, parts)
    assert set(components) == {"cost", "quantization"}
    assert torch.allclose(total, components["cost"] + components["quantization"], atol=1e-6)


def test_gradients_reach_decoder_and_quantisation_chain():
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(16, 16, 16),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    model = RQVAE(cfg, in_dim=64)
    x = torch.randn(6, 64)
    q, parts, _, _ = model.rq(model.encoder(x))
    reconstructed = model.decoder(q) if hasattr(model, "decoder") else q
    criterion = build_loss(cfg)
    total, _ = criterion(reconstructed, x, parts)
    total.backward()
    dec = [p.grad for p in model.decoder.parameters() if p.grad is not None]
    enc = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    cod = [p.grad for layer in model.rq.vq_layers for p in layer.parameters() if p.grad is not None]
    assert dec and torch.cat([g.abs().flatten() for g in dec]).sum() > 0
    assert enc and torch.cat([g.abs().flatten() for g in enc]).sum() > 0
    assert cod and torch.cat([g.abs().flatten() for g in cod]).sum() > 0
