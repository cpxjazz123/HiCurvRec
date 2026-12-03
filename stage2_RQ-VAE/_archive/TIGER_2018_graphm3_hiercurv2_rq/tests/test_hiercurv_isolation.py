"""Issue #522: the Ricci anchor must not backprop into the encoder."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import ricci as RC  # noqa: E402
from model.model import RQVAE  # noqa: E402


def _config():
    return SimpleNamespace(
        hidden_sizes=(16,), codebook_dim=32, codebook_num=3,
        codebook_size=(8, 8, 8), dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50,
    )


def test_ricci_loss_updates_the_field_but_not_the_encoder():
    torch.manual_seed(23)
    model = RQVAE(_config(), in_dim=32)
    field = RC.HierCurvField()
    embeddings = torch.randn(12, 32)
    _, _, _, _, quantized = model(embeddings, return_quantized=True)
    kappa = torch.linspace(-0.2, 0.2, 12)
    valid = torch.ones(12, dtype=torch.bool)
    anchor = RC.ricci_loss(field, quantized, kappa, valid, weight=1.0)
    anchor.backward()
    for name, parameter in model.named_parameters():
        if name.startswith("encoder"):
            assert parameter.grad is None, name
    assert field.w_kappa.grad is not None and field.w_kappa.grad.abs().sum() > 0
    assert field.alpha0.grad is not None and field.alpha0.grad.abs().sum() > 0
    assert field.alpha3.grad is None


def test_decoupled_l3_curvature_has_no_ricci_gradient():
    torch.manual_seed(29)
    field = RC.HierCurvField()
    z = torch.randn(8, RC.DIM)
    kappa = torch.zeros(8)
    valid = torch.ones(8, dtype=torch.bool)
    loss = RC.ricci_loss(field, z, kappa, valid, weight=1.0)
    loss.backward()
    assert field.alpha3.grad is None
