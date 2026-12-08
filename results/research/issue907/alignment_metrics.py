"""Issue #907 independent paper-path checks for GHRQ-VAE."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_geohrq_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model.ghrq import (  # noqa: E402
    HyperbolicSTE, exp_map0, hyperbolic_distance_sq, log_map0, mobius_add,
    pairwise_hyperbolic_distance_sq, parallel_transport, project,
)
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue907"


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="ghrq",
                           ema_decay=0.99, sk_epsilon=0.0, sk_iters=0)


def tiny_model():
    torch.manual_seed(907)
    model = RQVAE(tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8) * 0.1)
    return model


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(16, 4) * 0.2
    y = torch.randn(16, 4) * 0.2
    ball = exp_map0(x, 1.0)
    back = log_map0(ball, 1.0)
    add = mobius_add(x, y, 1.0)
    x2 = x.pow(2).sum(-1, keepdim=True)
    y2 = y.pow(2).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    add_ref = (((1 + 2 * xy + y2) * x + (1 - x2) * y)
               / (1 + 2 * xy + x2 * y2))
    dist = hyperbolic_distance_sq(x, y, 1.0)
    diff = add - 0
    dist_ref = ((2.0) * torch.atanh((mobius_add(x, -y, 1.0).norm(dim=-1, keepdim=True))
                                    .clamp(max=1 - 1e-3))).pow(2)
    pair = pairwise_hyperbolic_distance_sq(x, y, 1.0)
    pair_ref = hyperbolic_distance_sq(x[:, None, :], y[None, :, :], 1.0).squeeze(-1)
    poincare_error = max(
        float((ball - torch.tanh(x.norm(dim=-1, keepdim=True)) * x
               / x.norm(dim=-1, keepdim=True).clamp_min(1e-15)).abs().max()),
        float((back - x).abs().max()),
        float((add - add_ref).abs().max()),
        float((dist - dist_ref).abs().max()),
        float((pair - pair_ref).abs().max()),
    )

    torch.manual_seed(5)
    px = project(torch.randn(6, 4), 1.0)
    pq = project(torch.randn(6, 4), 1.0)
    upstream = torch.randn(6, 4)
    input_x = px.clone().requires_grad_(True)
    out = HyperbolicSTE.apply(input_x, pq, 1.0, True)
    out.backward(upstream)
    lambda_q = 2 / (1 - (pq.pow(2).sum(-1, keepdim=True)).clamp_max(1 - 1e-5))
    expected_grad = parallel_transport(pq, px, upstream / lambda_q.pow(2), 1.0)
    ste_error = float((input_x.grad - expected_grad).abs().max())

    model = tiny_model()
    batch = torch.randn(12, 8) * 0.1
    model.train()
    reconstructed, parts, _, tokens = model(batch)
    total, components = trainer.CRITERION(reconstructed, batch, parts)
    recon_ref = F.mse_loss(reconstructed, batch) * trainer.RECON_WEIGHT
    quant_ref = sum(a + 0.25 * b for a, b in parts).mean() * trainer.QUANT_WEIGHT
    loss_error = max(
        float((components["reconstruction"] - recon_ref).abs()),
        float((components["quantization"] - quant_ref).abs()),
        float((total - recon_ref - quant_ref).abs()),
    )
    total.backward()
    grad_ok = (model.encoder.mlp[1].weight.grad is not None
               and torch.isfinite(model.encoder.mlp[1].weight.grad).all().item()
               and model.rq.vq_layers[0].embed.grad is not None)

    live = diagnostics.codebook_diagnostics(model, batch)
    latent_sigma = float(model.encoder(batch).var(dim=0, unbiased=False).mean())
    sigma2_match = abs(live["sigma2"] - latent_sigma)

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

    expected = {"lr": 1e-4, "recon_weight": 1000.0, "quant_weight": 0.01,
                "beta": 0.25, "batch": 4096, "epochs": 1000,
                "codebook_size": (256, 256, 256)}
    actual = {"lr": trainer.LR, "recon_weight": trainer.RECON_WEIGHT,
              "quant_weight": trainer.QUANT_WEIGHT, "beta": trainer.BETA,
              "batch": trainer.BATCH_SIZE_PER_RANK, "epochs": trainer.EPOCHS,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE)}
    payload = {
        "poincare_ops_error": poincare_error,
        "ste_gradient_error": ste_error,
        "forward_grad_finite": bool(grad_ok),
        "loss_weights_error": loss_error,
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
                      ("poincare_ops_error", "ste_gradient_error",
                       "forward_grad_finite", "loss_weights_error", "sigma2_match",
                       "optimizer_steps", "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
