"""Issue #687: QuaSID Eq. (5b) per-item, per-layer squared-L2 reduction."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from losses import build_loss  # noqa: E402
from losses.codebook import codebook_loss  # noqa: E402
from losses.commitment import commitment_loss  # noqa: E402
from losses.quantization import quantization_total  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _cfg():
    return SimpleNamespace(hidden_sizes=(8, 8), codebook_num=3, codebook_dim=6,
                           codebook_size=(16, 16, 16), beta=0.25, dropout=0.0,
                           vq_type="vq", ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def test_terms_are_per_item_squared_norms():
    torch.manual_seed(0)
    latent = torch.randn(4, 6)
    quantized = torch.randn(4, 6)
    cb = codebook_loss(latent, quantized)
    cm = commitment_loss(latent, quantized)
    assert cb.shape == (4,) and cm.shape == (4,)
    assert torch.allclose(cb, ((quantized - latent.detach()) ** 2).sum(-1), atol=1e-7)
    assert torch.allclose(cm, ((latent - quantized.detach()) ** 2).sum(-1), atol=1e-7)


def test_total_sums_layers_and_averages_items():
    torch.manual_seed(0)
    beta = 0.25
    pairs = []
    ref = 0.0
    for _ in range(3):
        latent = torch.randn(5, 6)
        quantized = torch.randn(5, 6)
        pairs.append((commitment_loss(latent, quantized),
                      codebook_loss(latent, quantized)))
        ref = ref + (((quantized - latent.detach()) ** 2).sum(-1)
                     + beta * ((latent - quantized.detach()) ** 2).sum(-1))
    ref = ref.mean()
    got = quantization_total(pairs, beta)
    assert got.shape == torch.Size([])
    assert abs(float(got) - float(ref)) < 1e-6
    # The old MSE-based scale is compared in the dedicated scale test below.


def test_new_scale_is_layers_times_dimension_over_the_old_reduction():
    torch.manual_seed(0)
    beta = 0.25
    pairs, latents, quants = [], [], []
    for _ in range(3):
        latent = torch.randn(5, 6)
        quantized = torch.randn(5, 6)
        latents.append(latent)
        quants.append(quantized)
        pairs.append((commitment_loss(latent, quantized),
                      codebook_loss(latent, quantized)))
    new = float(quantization_total(pairs, beta))
    old = sum(float(torch.nn.functional.mse_loss(q, r.detach())
                    + beta * torch.nn.functional.mse_loss(r, q.detach()))
              for r, q in zip(latents, quants)) / 3
    assert abs(new / old - 3 * 6) < 1e-5


def test_real_model_criterion_matches_the_independent_687_reference():
    torch.manual_seed(0)
    config = _cfg()
    model = RQVAE(config, in_dim=12)
    batch = torch.randn(6, 12)
    reconstructed, parts, _, tokens = model(batch)
    criterion = build_loss({"beta": 0.25, "losses": ("reconstruction", "quantization")})
    total, components = criterion(reconstructed, batch, parts)
    latent = model.encoder(batch)
    residual = latent
    ref = torch.zeros(batch.shape[0])
    for level, layer in enumerate(model.rq.vq_layers):
        code = layer.embed_code(tokens[:, level])
        ref = ref + ((code - residual.detach()) ** 2).sum(-1)
        ref = ref + 0.25 * ((residual - code.detach()) ** 2).sum(-1)
        residual = residual - code
    ref = ref.mean()
    assert abs(float(components["quantization"].detach()) - float(ref)) < 1e-6
    # Stop-gradient: direct gradients stay on their own side.
    cb_pairs = [(torch.zeros_like(ref), codebook_loss(latent, quantized.detach()))
                for quantized in [model.rq.vq_layers[0].embed_code(tokens[:, 0])]]
    del cb_pairs
    q0 = model.rq.vq_layers[0].embed_code(tokens[:, 0]).detach().clone().requires_grad_(True)
    r0 = latent.detach().clone().requires_grad_(True)
    codebook_loss(r0, q0).mean().backward()
    assert r0.grad is None or float(r0.grad.abs().sum()) == 0.0
    assert q0.grad is not None and float(q0.grad.abs().sum()) > 0.0
    r1 = latent.detach().clone().requires_grad_(True)
    q1 = model.rq.vq_layers[0].embed_code(tokens[:, 0]).detach().clone().requires_grad_(True)
    commitment_loss(r1, q1).mean().backward()
    assert q1.grad is None or float(q1.grad.abs().sum()) == 0.0
    assert r1.grad is not None and float(r1.grad.abs().sum()) > 0.0
