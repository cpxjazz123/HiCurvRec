"""Issue #917 independent checks for CoST's v2 contract."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_cost3_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from distances import build_distance  # noqa: E402
from losses import COST_WEIGHT, OBJECTIVE_QUANTIZATION_COEFFICIENT  # noqa: E402
from losses.cost import COST_TEMPERATURE, cost_reconstruction_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue917"


def tiny_config():
    return SimpleNamespace(hidden_sizes=(16,), codebook_num=3,
                           codebook_size=(4, 4, 4), codebook_dim=96,
                           dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, sk_epsilon=-1.0, sk_iters=-1,
                           fix_code_embs=False)


def tiny_model():
    torch.manual_seed(917)
    return RQVAE(tiny_config(), in_dim=8, distance=build_distance())


def main() -> None:
    trainer._initialised = False
    model = tiny_model()
    embeddings = torch.randn(32, 8) * 0.1
    live = diagnostics.codebook_diagnostics(model, embeddings)
    sigma2 = float(model.encoder(embeddings).var(dim=0, unbiased=False).mean())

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

    from torch.utils.data import DataLoader, TensorDataset
    train_x = torch.randn(8, 8) * 0.1
    loader = DataLoader(TensorDataset(train_x, torch.arange(8)), batch_size=4,
                        shuffle=False)
    optimizer = CountingAdam(model.parameters(), lr=1e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0, epoch=1,
                                train_embeddings=train_x, rank=0, world_size=1)

    # Direct check of the CoST loss at a fixed temperature and weight.
    x = torch.randn(4, 8)
    x_hat = torch.randn(4, 8)
    direct = cost_reconstruction_loss(x, x_hat, temperature=COST_TEMPERATURE)
    logits = (torch.nn.functional.normalize(x, dim=-1)
              @ torch.nn.functional.normalize(x_hat, dim=-1).t()) / COST_TEMPERATURE
    reference = torch.nn.functional.cross_entropy(
        logits, torch.arange(4)).mean() * 1.0
    # The group sum / item count equals the mean cross entropy for one group.
    cost_error = float((direct - torch.nn.functional.cross_entropy(
        logits, torch.arange(4), reduction="sum") / 4).abs())

    expected = {"lr": 1e-4, "weight_decay": 1e-4, "beta": 0.25,
                "batch": 4096, "epochs": 1000, "codebook_dim": 96,
                "codebook_size": (64, 64, 64)}
    actual = {"lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
              "beta": trainer.BETA, "batch": trainer.BATCH_SIZE_PER_RANK,
              "epochs": trainer.EPOCHS, "codebook_dim": trainer.CODEBOOK_DIM,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE)}
    payload = {
        "sigma2_match": abs(live["sigma2"] - sigma2),
        "cost_formula_error": cost_error,
        "cost_weight": COST_WEIGHT,
        "cost_temperature": COST_TEMPERATURE,
        "quantization_objective_coefficient": OBJECTIVE_QUANTIZATION_COEFFICIENT,
        "optimizer": trainer.OPTIMIZER,
        "optimizer_steps": float(optimizer.steps),
        "scheduler_steps": float(scheduler.steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "diagnostics": live,
        "parameter_errors": {key: 0.0 if actual[key] == expected[key] else 1.0
                             for key in expected},
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("sigma2_match", "cost_formula_error", "cost_weight",
                       "cost_temperature", "optimizer", "optimizer_steps",
                       "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
