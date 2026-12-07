"""Issue #874: per-batch updates, paper parameters and R3 diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402
from r3 import LAMBDA_METRIC, TOP_K  # noqa: E402


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2)


def tiny_model():
    torch.manual_seed(874)
    model = RQVAE(tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def tiny_loader():
    from torch.utils.data import DataLoader, TensorDataset

    return DataLoader(TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)


def run_epoch(audit=None):
    model = tiny_model()
    optimizer = CountingAdamW(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, tiny_loader(), torch.device("cpu"), optimizer,
                                scheduler, grad_clip=0.0, audit=audit, audit_batches=2)
    return model, optimizer, scheduler, stats


def test_per_batch_optimizer_and_scheduler_steps():
    _, optimizer, scheduler, stats = run_epoch()
    assert optimizer.steps == 3
    assert scheduler.last_epoch == 3
    assert stats["steps"] == 3.0


def test_scale_audit_reconstruction_and_metric_terms():
    audit: dict = {}
    run_epoch(audit=audit)
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "metric"} <= set(first["losses"])
    assert {"reconstruction", "metric"} <= set(first["grad_norm_share"])
    assert first["losses"]["reconstruction"] > 0


def test_paper_parameter_alignment():
    assert trainer.LR == 5e-4
    assert trainer.WEIGHT_DECAY == 1e-5
    assert trainer.OPTIMIZER == "AdamW"
    assert trainer.BATCH_SIZE_PER_RANK == 4096
    assert trainer.EPOCHS == 1000
    assert tuple(trainer.CODEBOOK_SIZE) == (256, 256, 256)
    assert LAMBDA_METRIC == 0.01
    assert TOP_K == 4


def test_diagnostics_use_var_z():
    model = tiny_model()
    embeddings = torch.randn(64, 8) * 0.1
    report = diagnostics.codebook_diagnostics(model, embeddings)
    latent_sigma = float(model.encoder(embeddings).var(dim=0, unbiased=False).mean())
    assert abs(report["sigma2"] - latent_sigma) <= 1e-9
    assert report["sigma2_mode"] == "1.0*Var(Z)"
    assert len(report["levels"]) == 3
    for level in report["levels"]:
        assert level["used_codes"] > 0
        assert level["perplexity"] >= 1.0
        assert 0.0 < level["O_pi"] <= 1.0
        assert level["K_eff"] >= 1.0
