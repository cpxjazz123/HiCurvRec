"""Issue #910 independent paper-path checks for SimVQ / SimRQ."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_simrq_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from losses import quantization_total  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue910"


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="simrq",
                           ema_decay=0.99, sk_epsilon=0.0, sk_iters=0,
                           fix_code_embs=False)


def tiny_model():
    torch.manual_seed(910)
    return RQVAE(tiny_config(), in_dim=8)


def main() -> None:
    model = tiny_model()
    frozen = all(not parameter.requires_grad
                 for layer in model.rq.vq_layers
                 for parameter in layer.embed.parameters())
    base_std = max(abs(float(layer.embed.weight.std()) - layer.dim ** -0.5)
                   for layer in model.rq.vq_layers)
    codebook = model.rq.vq_layers[0].get_code_embs()
    codebook_ref = model.rq.vq_layers[0].embed_proj(
        model.rq.vq_layers[0].embed.weight)
    codebook_error = float((codebook - codebook_ref).abs().max())

    x = torch.randn(12, 8)
    model.train()
    reconstructed, parts, _, tokens = model(x)
    recon = F.mse_loss(reconstructed, x)
    quant = quantization_total(parts, model.rq.vq_beta)
    commit_ref = 0.0
    codebook_ref_loss = 0.0
    for commitment, codebook_part in parts:
        commit_ref += 0.25 * commitment
        codebook_ref_loss += codebook_part
    commit_ref = commit_ref / len(parts)
    codebook_ref_loss = codebook_ref_loss / len(parts)
    beta_error = max(
        float((quant - (commit_ref + codebook_ref_loss)).abs()),
        float((parts[0][0] - F.mse_loss(
            model.rq.vq_layers[0].get_code_embs()[
                tokens[:, 0]].detach(),
            model.encoder(x)).abs())),
    )
    total, components = trainer.CRITERION(reconstructed, x, parts)
    loss_error = float((total - components["reconstruction"]
                        - components["quantization"]).abs())

    live = diagnostics.codebook_diagnostics(model, x)
    sigma2 = float(model.encoder(x).var(dim=0, unbiased=False).mean())
    sigma2_match = abs(live["sigma2"] - sigma2)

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
    optimizer = CountingAdamW(model.parameters(), lr=1e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0)

    expected = {"lr": 1e-4, "beta": 0.25, "commit_weight": 1.0,
                "batch": 4096, "epochs": 1000,
                "codebook_size": (256, 256, 256)}
    actual = {"lr": trainer.LR, "beta": trainer.BETA, "commit_weight": 1.0,
              "batch": trainer.BATCH_SIZE_PER_RANK, "epochs": trainer.EPOCHS,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE)}
    payload = {
        "frozen_base": bool(frozen),
        "base_std_error": float(base_std),
        "codebook_projection_error": codebook_error,
        "beta_placement_error": beta_error,
        "loss_sum_error": loss_error,
        "sigma2_match": sigma2_match,
        "diagnostics": live,
        "optimizer_steps": float(optimizer.steps),
        "scheduler_steps": float(scheduler.steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "parameter_errors": {key: 0.0 if actual[key] == expected[key] else 1.0
                             for key in expected},
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("frozen_base", "base_std_error", "codebook_projection_error",
                       "beta_placement_error", "loss_sum_error", "sigma2_match",
                       "optimizer_steps", "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
