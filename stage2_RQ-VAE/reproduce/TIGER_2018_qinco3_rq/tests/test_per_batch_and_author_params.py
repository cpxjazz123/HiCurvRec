"""Issue #852: per-batch optimiser, author parameters and QINCo diagnostics."""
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


class CountingAdam(torch.optim.Adam):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steps = 0

    def step(self, *args, **kwargs):
        self.steps += 1
        return super().step(*args, **kwargs)


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="qinco",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2)


def tiny_model():
    torch.manual_seed(852)
    model = RQVAE(tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def tiny_loader():
    from torch.utils.data import DataLoader, TensorDataset

    return DataLoader(TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)


def run_epoch(audit=None):
    model = tiny_model()
    optimizer = CountingAdam(model.parameters(), lr=1e-4)
    stats = trainer.train_epoch(model, tiny_loader(), optimizer, torch.device("cpu"),
                                grad_clip=0.0, audit=audit, audit_batches=2)
    return model, optimizer, stats


def test_per_batch_optimizer_steps_are_not_accumulated():
    _, optimizer, stats = run_epoch()
    assert optimizer.steps == 3
    assert stats["steps"] == 3.0


def test_scale_audit_records_all_three_terms():
    audit: dict = {}
    run_epoch(audit=audit)
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "quantization", "prefix_reconstruction"} <= set(first["losses"])
    assert {"reconstruction", "quantization", "prefix_reconstruction"} <= set(
        first["grad_norm_share"])
    assert first["grad_norm_share"]["reconstruction"] > 0
    assert first["grad_norm_share"]["quantization"] > 0


def test_author_parameter_alignment():
    assert trainer.OPTIMIZER == "Adam"
    assert trainer.BATCH_SIZE_PER_RANK == 1024
    assert trainer.LR == 1e-4
    assert trainer.WEIGHT_DECAY == 0.0
    assert trainer.GRADIENT_CLIP_NORM == 0.0
    assert trainer.SINGLE_CARD_BATCH == 1024
    assert trainer.PLATEAU_FACTOR == 0.1
    assert trainer.PLATEAU_PATIENCE == 10
    assert trainer.PLATEAU_MIN_LR_FACTOR == 1e-2
    assert trainer.PLATEAU_THRESHOLD == 1e-10


def test_plateau_is_epoch_level_and_reduces_after_patience():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([parameter], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=trainer.PLATEAU_FACTOR,
        patience=trainer.PLATEAU_PATIENCE, threshold=trainer.PLATEAU_THRESHOLD,
        min_lr=trainer.LR * trainer.PLATEAU_MIN_LR_FACTOR)
    # PyTorch waits patience+1 bad epochs before the factor is applied.
    for _ in range(trainer.PLATEAU_PATIENCE + 1):
        scheduler.step(1.0)
    assert optimizer.param_groups[0]["lr"] == 1e-4
    scheduler.step(1.0)
    assert abs(optimizer.param_groups[0]["lr"] - 1e-5) < 1e-15


def test_diagnostics_report_paper_numbers():
    model = tiny_model()
    report = diagnostics.codebook_diagnostics(model, torch.randn(64, 8))
    assert len(report["levels"]) == 3
    for level in report["levels"]:
        assert level["used_codes"] > 0
        assert level["perplexity"] >= 1.0
        assert level["K_eff"] > 0
        assert level["sigma2"] > 0
