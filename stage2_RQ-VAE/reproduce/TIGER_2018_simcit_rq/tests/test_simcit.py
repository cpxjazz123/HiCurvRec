"""Mechanism tests for SimCIT (Issue #965). Run with the Stage2 interpreter."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

TREE = Path(__file__).resolve().parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

import simcit  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model.model import RQVAE  # noqa: E402


def tiny_config(**overrides):
    values = dict(hidden_sizes=(16, 8), projection_hidden=(8,),
                  codebook_num=3, codebook_size=8, codebook_dim=4,
                  tau=0.1, alpha_init=0.2, alpha_final=1e-4)
    values.update(overrides)
    return SimpleNamespace(**values)


def tiny_model(seed: int = 0) -> RQVAE:
    torch.manual_seed(seed)
    return RQVAE(tiny_config(), in_dim=6)


def test_nt_xent_matches_independent_numpy():
    torch.manual_seed(0)
    anchors = torch.randn(5, 7)
    positives = torch.randn(5, 7)
    got = float(simcit.nt_xent(anchors, positives, 0.1))
    logits = anchors.numpy() @ positives.numpy().T / 0.1
    logits = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    want = float(-log_probs[np.arange(5), np.arange(5)].mean())
    assert got == pytest.approx(want, rel=1e-6)


def test_soft_assignment_normalised_and_residual_telescopes():
    model = tiny_model().eval()
    z = torch.randn(9, 4)
    reconstructed, residual = model.quantizer.soft_quantize(z, alpha=0.2, gumbel=False)
    # Paper Eq. (soft_assign_3): z_hat = sum_l sum_k c_l^k e_k = z - r_L.
    assert torch.allclose(z - residual, reconstructed, atol=1e-5)
    weights, _ = model.quantizer.assign_soft(z, 0.2, gumbel=False, level=0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(9), atol=1e-6)


def test_alpha_to_zero_reduces_to_hard_argmin():
    model = tiny_model().eval()
    z = torch.randn(11, 4)
    hard, _ = model.quantizer.hard_quantize(z)
    with torch.no_grad():
        weights, _ = model.quantizer.assign_soft(z, alpha=1e-8, gumbel=False, level=0)
    soft_codes = weights.argmax(dim=-1)
    assert torch.equal(soft_codes, hard[:, 0])
    assert torch.all(weights.max(dim=-1).values > 0.999999)


def test_each_level_has_its_own_codebook():
    model = tiny_model()
    layers = model.rq.vq_layers
    assert len(layers) == 3
    assert all(layer.n_embed == 8 for layer in layers)
    assert len(model.quantizer.layers) == 3
    for level, layer in enumerate(layers):
        assert torch.equal(layer.get_code_embs(), model.quantizer.layers[level].embed.weight)


def test_alpha_schedule_endpoints_and_monotonicity():
    model = tiny_model()
    total = 100
    values = [model.alpha_at(step, total) for step in range(total)]
    assert values[0] == pytest.approx(0.2)
    assert values[-1] == pytest.approx(1e-4)
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_projection_head_and_encoder_receive_gradient():
    model = tiny_model()
    embeddings = torch.randn(12, 6)
    loss, _, _ = model(embeddings, alpha=0.2, gumbel=False)
    loss.backward()
    encoder_grads = [p.grad.abs().sum() for p in model.encoder.parameters() if p.grad is not None]
    projection_grads = [p.grad.abs().sum() for p in model.projection.parameters() if p.grad is not None]
    codebook_grad = model.quantizer.layers[0].embed.weight.grad
    assert encoder_grads and float(sum(encoder_grads)) > 0
    assert projection_grads and float(sum(projection_grads)) > 0
    assert codebook_grad is not None and float(codebook_grad.abs().sum()) > 0


def test_no_reconstruction_or_decoder_path():
    model = tiny_model()
    assert not hasattr(model, "decoder")
    embeddings = torch.randn(4, 6)
    loss, h, h_hat = model(embeddings, alpha=0.2, gumbel=False)
    assert loss.ndim == 0 and h.shape == h_hat.shape == (4, 4)


def test_export_hard_codes_are_reload_stable(tmp_path):
    torch.manual_seed(3)
    model = tiny_model(3)
    embeddings = torch.randn(20, 6)
    with torch.no_grad():
        model.init_codebook(embeddings, seed=42)
    codes = model.get_indices(embeddings)
    path = tmp_path / "ckpt.pth"
    torch.save({"state_dict": model.state_dict(), "epoch": 1}, path)
    restored = RQVAE(tiny_config(), in_dim=6)
    restored.load_state_dict(torch.load(path)["state_dict"])
    restored.eval()
    again = restored.get_indices(embeddings)
    assert torch.equal(codes, again)


def test_one_optimizer_step_per_batch():
    torch.manual_seed(0)
    model = tiny_model()
    loader = DataLoader(TensorDataset(torch.randn(5, 6)), batch_size=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    steps = []
    original = optimizer.step

    def counted_step(*args, **kwargs):
        steps.append(1)
        return original(*args, **kwargs)

    optimizer.step = counted_step
    stats = trainer.train_epoch(model, loader, torch.device("cpu"),
                                optimizer, scheduler, step0=0, total_steps=10,
                                alpha_total_steps=10, grad_clip=1.0)
    assert int(stats["steps"]) == 3 == len(steps)
    assert math.ceil(5 / 2) == 3


def test_input_scale_standardises_the_latent():
    torch.manual_seed(1)
    model = tiny_model(1)
    embeddings = torch.randn(101, 6) * 3.0 + 0.5
    with torch.no_grad():
        model.set_input_scale(embeddings)
        encoded = model.encode(embeddings)
    assert float(encoded.mean().abs()) < 1e-5
    assert float(encoded.std(dim=0, unbiased=False).mean()) == pytest.approx(1.0, rel=1e-5)
