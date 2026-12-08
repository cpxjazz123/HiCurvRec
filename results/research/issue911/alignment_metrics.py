"""Issue #911 independent checks for DIGER's v2 contract."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_diger_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from distances import build_distance  # noqa: E402
from model.auto_sigma import AutoSigmaGumbel  # noqa: E402
from model.diger import DIGER_TAU  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue911"


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="diger",
                           ema_decay=0.99, sk_epsilon=0.0, sk_iters=0,
                           fix_code_embs=False)


def tiny_model():
    torch.manual_seed(911)
    return RQVAE(tiny_config(), in_dim=8, distance=build_distance())


def main() -> None:
    model = tiny_model()
    embeddings = torch.randn(64, 8) * 0.1
    live = diagnostics.codebook_diagnostics(model, embeddings)
    sigma2 = float(model.encoder(embeddings).var(dim=0, unbiased=False).mean())
    mean_sigma = float(model.rq.mean_sigma())
    mean_sigma_ref = float(torch.stack([layer.mean_sigma()
                                        for layer in model.rq.vq_layers]).mean())

    uncertainty_error = 0.0
    for task_loss in (0.5, 1.999, 2.0, 5.0):
        for sigma in (-1.0, 0.0, 1.0):
            task = torch.tensor(task_loss)
            value = AutoSigmaGumbel.compute_uncertainty_loss(
                task, torch.tensor(sigma))
            if task_loss >= 2.0:
                k, c = 0.458145, 1.361442
            else:
                k, c = 0.018127, 0.036916
            ref = task * torch.exp(-k * torch.tensor(sigma)) + c * torch.tensor(sigma)
            uncertainty_error = max(uncertainty_error,
                                    float((value - ref).abs()))
    wired_error = float((model.rq.uncertainty_loss(torch.tensor(0.5))
                         - AutoSigmaGumbel.compute_uncertainty_loss(
                             torch.tensor(0.5), model.rq.mean_sigma())).abs())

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

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8) * 0.1), batch_size=2,
        shuffle=False)
    optimizer = CountingAdamW(model.parameters(), lr=1e-5)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    audit: dict = {}
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0, audit=audit, audit_batches=2)

    expected = {"lr": 1e-5, "weight_decay": 0.05, "beta": 0.25,
                "gumbel_tau": 2.0, "batch": 4096, "epochs": 1000,
                "codebook_size": (256, 256, 256), "codebook_dim": 32}
    actual = {"lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
              "beta": trainer.BETA, "gumbel_tau": DIGER_TAU,
              "batch": trainer.BATCH_SIZE_PER_RANK, "epochs": trainer.EPOCHS,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE),
              "codebook_dim": trainer.CODEBOOK_DIM}
    term_names = sorted(audit["batches"][0]["losses"])
    payload = {
        "sigma2_match": abs(live["sigma2"] - sigma2),
        "mean_sigma_error": abs(mean_sigma - mean_sigma_ref),
        "uncertainty_formula_error": uncertainty_error,
        "uncertainty_wiring_error": wired_error,
        "diagnostics": live,
        "optimizer_steps": float(optimizer.steps),
        "scheduler_steps": float(scheduler.steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "audit_terms": term_names,
        "audit_grad_share": audit["batches"][0]["grad_norm_share"],
        "parameter_errors": {key: 0.0 if actual[key] == expected[key] else 1.0
                             for key in expected},
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("sigma2_match", "mean_sigma_error",
                       "uncertainty_formula_error", "optimizer_steps",
                       "scheduler_steps", "audit_terms", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
