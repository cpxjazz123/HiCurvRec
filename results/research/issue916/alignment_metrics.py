"""Issue #916 independent checks for HyperVQ's v2 contract."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_hypervq_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from distances import build_distance  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue916"


def tiny_config():
    return SimpleNamespace(hidden_sizes=(16,), codebook_num=3,
                           codebook_size=(8, 8, 8), codebook_dim=32,
                           dropout=0.0, beta=0.25, vq_type="hypervq",
                           ema_decay=0.99, sk_epsilon=0.0, sk_iters=0,
                           fix_code_embs=False)


def tiny_model():
    torch.manual_seed(916)
    return RQVAE(tiny_config(), in_dim=8, distance=build_distance())


def main() -> None:
    model = tiny_model()
    embeddings = torch.randn(64, 8) * 0.1
    live = diagnostics.codebook_diagnostics(model, embeddings)
    sigma2 = float(model.encoder(embeddings).var(dim=0, unbiased=False).mean())
    tangent_norm_error = max(
        abs(float(layer.code_vectors().norm(dim=-1).mean())
            - float(layer.r.detach().abs().mean()))
        for layer in model.rq.vq_layers)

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

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8) * 0.1), batch_size=2,
        shuffle=False)
    optimizer = CountingAdam(model.parameters(), lr=3e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0)

    expected = {"lr": 3e-4, "weight_decay": 1e-4, "beta": 0.25,
                "batch": 4096, "epochs": 1000,
                "codebook_size": (256, 256, 256)}
    actual = {"lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
              "beta": trainer.BETA, "batch": trainer.BATCH_SIZE_PER_RANK,
              "epochs": trainer.EPOCHS,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE)}
    payload = {
        "sigma2_match": abs(live["sigma2"] - sigma2),
        "tangent_norm_error": tangent_norm_error,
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
                      ("sigma2_match", "tangent_norm_error", "optimizer",
                       "optimizer_steps", "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
