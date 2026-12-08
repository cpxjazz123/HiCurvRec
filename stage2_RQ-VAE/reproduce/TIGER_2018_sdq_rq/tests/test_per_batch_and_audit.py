"""Issue #908: SDQ per-batch updates, author loss scale and Var(Z) diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from losses.reconstruction import reconstruction_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


class CountingScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, *args, **kwargs):
        self.steps = -1
        super().__init__(*args, **kwargs)

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


def features():
    torch.manual_seed(908)
    x = torch.randn(64, 8)
    x = x - x.mean(0, keepdim=True)
    return torch.nn.functional.normalize(x, dim=-1)


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=1.0, vq_type="sdq",
                           ema_decay=0.99, sk_epsilon=0.0, sk_iters=0)


def tiny_model():
    model = RQVAE(tiny_config(), in_dim=8, graph_features=features())
    model.init_codebook(features(), torch.arange(64))
    return model


def tiny_loader():
    from torch.utils.data import DataLoader, TensorDataset
    x = features()[:6]
    return DataLoader(TensorDataset(x, torch.arange(6)), batch_size=2, shuffle=False)


def test_per_batch_optimizer_and_scheduler_steps():
    model = tiny_model()
    optimizer = CountingAdamW(model.parameters(), lr=5e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, tiny_loader(), torch.device("cpu"),
                                optimizer, scheduler, grad_clip=0.0)
    assert optimizer.steps == 3
    assert scheduler.steps == 3
    assert stats["steps"] == 3.0


def test_reconstruction_is_per_item_squared_l2():
    a = torch.randn(4, 8)
    b = torch.randn(4, 8)
    expected = (a - b).pow(2).sum(-1).mean()
    assert torch.allclose(reconstruction_loss(a, b), expected)
    assert torch.allclose(reconstruction_loss(a, b), torch.nn.functional.mse_loss(a, b) * 8)


def test_official_parameter_alignment():
    assert trainer.LR == 5e-4
    assert trainer.WEIGHT_DECAY == 0.0
    assert trainer.BETA == 1.0
    assert trainer.BATCH_SIZE_PER_RANK == 4096
    assert trainer.EPOCHS == 1000
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)


def test_scale_audit_reconstruction_and_quantization_terms():
    model = tiny_model()
    optimizer = CountingAdamW(model.parameters(), lr=5e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    audit: dict = {}
    trainer.train_epoch(model, tiny_loader(), torch.device("cpu"),
                        optimizer, scheduler, grad_clip=0.0, audit=audit,
                        audit_batches=2)
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "quantization"} <= set(first["losses"])
    assert {"reconstruction", "quantization"} <= set(first["grad_norm_share"])
    assert first["losses"]["reconstruction"] > 0


def test_diagnostics_use_var_z():
    model = tiny_model()
    report = diagnostics.codebook_diagnostics(model, features())
    latent_sigma = None
    with torch.no_grad():
        latent_sigma = float(model.encoder(features()).var(dim=0, unbiased=False).mean())
    assert abs(report["sigma2"] - latent_sigma) <= 1e-9
    assert report["sigma2_mode"] == "1.0*Var(Z)"
    assert len(report["levels"]) == 2
    for level in report["levels"]:
        assert level["used_codes"] > 0
        assert level["perplexity"] >= 1.0
        assert 0.0 < level["O_pi"] <= 1.0
        assert level["K_eff"] >= 1.0
