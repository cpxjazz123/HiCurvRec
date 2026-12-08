"""Issue #917: CoST per-batch updates, Adam/lr and three-term audit."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from distances import build_distance  # noqa: E402
from model.model import RQVAE  # noqa: E402


class CountingAdam(torch.optim.Adam):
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


def tiny_config():
    return SimpleNamespace(hidden_sizes=(16,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=96,
                           dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, sk_epsilon=-1.0, sk_iters=-1,
                           fix_code_embs=False)


def tiny_model():
    torch.manual_seed(917)
    return RQVAE(tiny_config(), in_dim=8, distance=build_distance())


def tiny_loader():
    from torch.utils.data import DataLoader, TensorDataset
    return DataLoader(TensorDataset(torch.randn(8, 8) * 0.1,
                                    torch.arange(8, dtype=torch.long)),
                      batch_size=4, shuffle=False)


def test_per_batch_optimizer_and_scheduler_steps():
    trainer._initialised = False
    model = tiny_model()
    optimizer = CountingAdam(model.parameters(), lr=1e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(
        model, tiny_loader(), torch.device("cpu"), optimizer, scheduler, 0.0,
        epoch=1, train_embeddings=torch.randn(8, 8) * 0.1, rank=0, world_size=1)
    assert optimizer.steps == 2
    assert scheduler.steps == 2
    assert stats["steps"] == 2


def test_paper_optimizer_and_loss_alignment():
    assert trainer.OPTIMIZER == "Adam"
    assert trainer.LR == 1e-4
    assert trainer.WEIGHT_DECAY == 1e-4
    assert trainer.BETA == 0.25
    assert trainer.CODEBOOK_DIM == 96
    assert tuple(trainer.CODEBOOK_SIZE) == (64, 64, 64)
    assert trainer.CRITERION.terms == ("reconstruction", "quantization", "cost")
    from losses import COST_WEIGHT, OBJECTIVE_QUANTIZATION_COEFFICIENT
    from losses.cost import COST_TEMPERATURE
    assert COST_WEIGHT == 0.1
    assert COST_TEMPERATURE == 0.1
    assert OBJECTIVE_QUANTIZATION_COEFFICIENT == 2.0


def test_scale_audit_captures_three_terms():
    trainer._initialised = False
    model = tiny_model()
    optimizer = CountingAdam(model.parameters(), lr=1e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    audit: dict = {}
    trainer.train_epoch(
        model, tiny_loader(), torch.device("cpu"), optimizer, scheduler, 0.0,
        epoch=1, train_embeddings=torch.randn(8, 8) * 0.1, rank=0, world_size=1,
        audit=audit, audit_batches=2)
    assert len(audit["batches"]) == 2
    first = audit["batches"][0]
    assert {"reconstruction", "quantization", "cost"} <= set(first["losses"])
    assert {"reconstruction", "quantization", "cost"} <= set(first["grad_norm_share"])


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

def test_unique_assignment_fills_every_level0_code():
    model = tiny_model()
    latent = torch.randn(32, 96)
    codes = torch.zeros(32, 3, dtype=torch.long)
    codes[:, 1] = torch.arange(32) % 4
    codes[:, 2] = (torch.arange(32) // 4) % 4
    ids = torch.arange(32)
    out = model.rq._dedupe_triples(latent, codes, ids)
    assert len(torch.unique(out, dim=0)) == 32
    assert len(torch.unique(out[:, 0])) == 4

def test_dead_level0_rows_are_rebalanced_by_kmeans():
    model = tiny_model()
    embeddings = torch.randn(64, 8) * 0.1
    table = model.rq.vq_layers[0].get_code_embs()
    with torch.no_grad():
        table.copy_(table[0].expand_as(table))
    l0, l1, l2 = trainer._restart_dead_level0(model, embeddings, torch.device("cpu"))
    assert l0 == 4
