"""Issue #854: per-batch updates, paper parameters and HG-Rec diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from hyper_rq import CURVATURE  # noqa: E402
from model import RQVAE  # noqa: E402


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=4, dropout=0.0, beta=0.5, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def tiny_model():
    torch.manual_seed(854)
    model = RQVAE(tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def tiny_loader():
    from torch.utils.data import DataLoader, TensorDataset

    return DataLoader(TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)


def run_epoch(audit=None):
    model = tiny_model()
    optimizer = CountingAdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, tiny_loader(), optimizer, scheduler,
                                torch.device("cpu"), grad_clip=0.0,
                                audit=audit, audit_batches=2)
    return model, optimizer, scheduler, stats


def test_per_batch_optimizer_and_scheduler_steps():
    _, optimizer, scheduler, stats = run_epoch()
    assert optimizer.steps == 3
    assert scheduler.last_epoch == 3
    assert stats["steps"] == 3.0


def test_scale_audit_records_three_hyperbolic_terms():
    audit: dict = {}
    run_epoch(audit=audit)
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "commitment", "codebook"} <= set(first["losses"])
    assert {"reconstruction", "commitment", "codebook"} <= set(first["grad_norm_share"])
    assert first["grad_norm_share"]["reconstruction"] > 0


def test_paper_parameter_alignment():
    assert trainer.LR == 0.001
    assert trainer.WEIGHT_DECAY == 0.0
    assert trainer.BETA == 0.5
    assert trainer.OPTIMIZER == "AdamW"
    assert tuple(trainer.CODEBOOK_SIZE) == (64, 128, 256)
    assert trainer.BATCH_SIZE_PER_RANK == 4096
    assert trainer.SINGLE_CARD_BATCH == 4096
    assert CURVATURE == 1.0


def test_diagnostics_use_the_poincare_codebook():
    model = tiny_model()
    report = diagnostics.codebook_diagnostics(model, torch.randn(64, 8))
    assert len(report["levels"]) == 3
    for level in report["levels"]:
        assert level["used_codes"] > 0
        assert level["perplexity"] >= 1.0
        assert 0.0 < level["O_pi"] <= 1.0
        assert level["K_eff"] >= 1.0
        assert level["sigma2"] > 0
    assert "Poincare" in report["metric"]
