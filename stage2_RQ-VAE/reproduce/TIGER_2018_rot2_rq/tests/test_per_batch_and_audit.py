"""Issue #850: per-batch updates, author schedule, scale audit and diagnostics."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402


class CountingOptimizer(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


def tiny_config():
    from types import SimpleNamespace

    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=4, dropout=0.0, beta=1.0, vq_type="rot",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2)


def tiny_model():
    torch.manual_seed(850)
    model = RQVAE(tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def tiny_loader():
    from torch.utils.data import DataLoader, TensorDataset

    data = TensorDataset(torch.randn(6, 8))
    return DataLoader(data, batch_size=2, shuffle=False)


def run_epoch(audit=None):
    model = tiny_model()
    optimizer = CountingOptimizer(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(
        model, tiny_loader(), optimizer, scheduler, torch.device("cpu"),
        grad_clip=0.0, audit=audit, audit_batches=2,
    )
    return model, optimizer, scheduler, stats


def test_per_batch_optimizer_and_scheduler_steps():
    _, optimizer, scheduler, stats = run_epoch()
    assert optimizer.steps == 3
    assert scheduler.last_epoch == 3
    assert stats["steps"] == 3.0


def test_scale_audit_records_primary_and_quantization_shares():
    audit: dict = {}
    run_epoch(audit=audit)
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "quantization"} <= set(first["losses"])
    assert {"reconstruction", "quantization"} <= set(first["grad_norm_share"])
    assert first["grad_norm_share"]["reconstruction"] > 0
    assert first["grad_norm_share"]["quantization"] > 0


def test_author_parameter_alignment():
    assert trainer.BATCH_SIZE_PER_RANK == 256
    assert trainer.LR == 1e-4
    assert trainer.WEIGHT_DECAY == 1e-4
    assert trainer.BETA == 1.0
    assert trainer.ADAM_BETAS == (0.9, 0.99)
    assert trainer.WARMUP_STEPS == 3000 and trainer.DECAY_STEPS == 50000
    assert trainer.SINGLE_CARD_BATCH == 256


def test_author_schedule_shape():
    schedule = torch.optim.lr_scheduler.LambdaLR(
        CountingOptimizer(tiny_model().parameters(), lr=1.0),
        lambda step: (float(step + 1) / trainer.WARMUP_STEPS
                      if step < trainer.WARMUP_STEPS else
                      trainer.MIN_LR_FACTOR if step > trainer.DECAY_STEPS else
                      trainer.MIN_LR_FACTOR + 0.5 * (1.0 + math.cos(
                          math.pi * (step - trainer.WARMUP_STEPS)
                          / (trainer.DECAY_STEPS - trainer.WARMUP_STEPS)))
                      * (1.0 - trainer.MIN_LR_FACTOR)),
    )
    values = []
    for step in (0, trainer.WARMUP_STEPS // 2, trainer.WARMUP_STEPS,
                 trainer.DECAY_STEPS, trainer.DECAY_STEPS + 1):
        values.append(schedule.lr_lambdas[0](step))
    assert values[0] == 1.0 / trainer.WARMUP_STEPS
    assert abs(values[2] - 1.0) < 1e-12
    assert abs(values[3] - trainer.MIN_LR_FACTOR) < 1e-9
    assert values[4] == trainer.MIN_LR_FACTOR


def test_diagnostics_report_paper_numbers():
    from types import SimpleNamespace

    torch.manual_seed(850)
    config = SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                             codebook_dim=4, dropout=0.0, beta=1.0, vq_type="rot",
                             ema_decay=0.99, fix_code_embs=False,
                             sk_epsilon=0.003, sk_iters=2)
    model = RQVAE(config, in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    report = diagnostics.codebook_diagnostics(model, torch.randn(64, 8))
    assert len(report["levels"]) == 3
    for level in report["levels"]:
        assert level["used_codes"] > 0
        assert level["perplexity"] >= 1.0
        assert level["K_eff"] > 0
        assert level["sigma2"] > 0
