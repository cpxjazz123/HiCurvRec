"""Issue #896 independent paper-path checks for HypRQ-VAE."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_hyprq_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model.hyperbolic import PoincareBall  # noqa: E402
from model.hyper_rq import HypResidualVectorQuantizer, HypVectorQuantizer  # noqa: E402
from model.model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue896"


def tiny_config():
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="hyprq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.0, sk_iters=0)


def tiny_model():
    torch.manual_seed(896)
    model = RQVAE(tiny_config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8) * 0.1)
    return model


def main() -> None:
    torch.manual_seed(0)
    ball = PoincareBall()
    x = torch.randn(16, 4) * 0.2
    exp = ball.expmap0(x)
    log = ball.logmap0(exp)
    y = torch.randn(16, 4) * 0.2
    add = ball.mobius_add(x, y)
    x2 = (x * x).sum(-1, keepdim=True)
    y2 = (y * y).sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    add_ref = (((1 + 2 * xy + y2) * x + (1 - x2) * y)
               / (1 + 2 * xy + x2 * y2))
    dist = ball.dist(x, y)
    diff2 = ((x - y) ** 2).sum(-1, keepdim=True)
    dist_ref = torch.acosh((1 + 2 * diff2 / ((1 - x2) * (1 - y2))).clamp_min(1 + 1e-12)).squeeze(-1)
    poincare_error = max(
        float((exp - torch.tanh(x.norm(dim=-1, keepdim=True)) * x
               / x.norm(dim=-1, keepdim=True).clamp_min(1e-15)).abs().max()),
        float((log - x).abs().max()),
        float((add - add_ref).abs().max()),
        float((dist - dist_ref).abs().max()),
    )

    torch.manual_seed(11)
    vq = HypVectorQuantizer(8, 4, ball, beta=0.25, sk_epsilon=0.0, sk_iters=0)
    points = ball.expmap0(torch.randn(5, 4) * 0.1).requires_grad_(True)
    x_q, (commit, code), unused, idx = vq(points, use_sk=False)
    codes = vq.embedding.weight.detach()
    expected_idx = ball.dist(points.detach()[:, None, :], codes[None, :, :]).argmin(-1)
    expected_code = codes[expected_idx]
    quant_error = max(
        float((x_q - expected_code).abs().max()),
        float((commit - ((x_q.detach() - points) ** 2).mean()).abs()),
        float((code - ((x_q - points.detach()) ** 2).mean()).abs()),
    )
    (commit + 0.25 * code).backward()
    quant_grad_ok = points.grad is not None and torch.isfinite(points.grad).all().item()

    torch.manual_seed(12)
    rq = HypResidualVectorQuantizer((8, 8), 4, ball, beta=0.25)
    points = ball.expmap0(torch.randn(6, 4) * 0.1)
    q, parts, _, tokens = rq(points, infer_use_sk=True)
    residual, agg = points, torch.zeros_like(points)
    for level, layer in enumerate(rq.vq_layers):
        code = layer.embedding(tokens[:, level])
        residual = ball.mobius_minus(residual, code)
        agg = ball.mobius_add(agg, code)
    recursion_error = float((q - agg).abs().max())

    model = tiny_model()
    batch = torch.randn(12, 8) * 0.1
    reconstructed, quant_parts, _, _ = model(batch)
    total, components = trainer.CRITERION(reconstructed, batch, quant_parts)
    quant_ref = sum(codebook + 0.25 * commitment
                    for commitment, codebook in quant_parts) / len(quant_parts)
    loss_error = max(
        float((components["reconstruction"] - F.mse_loss(reconstructed, batch)).abs()),
        float((components["quantization"] - quant_ref).abs()),
        float((total - components["reconstruction"] - components["quantization"]).abs()),
    )
    live = diagnostics.codebook_diagnostics(model, batch)
    latent_sigma = float(model.encoder(batch).var(dim=0, unbiased=False).mean())
    sigma2_match = abs(live["sigma2"] - latent_sigma)

    class CountingAdam(torch.optim.Adam):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.steps = 0

        def step(self, *args, **kwargs):
            self.steps += 1
            return super().step(*args, **kwargs)

    class CountingScheduler(torch.optim.lr_scheduler.LambdaLR):
        def __init__(self, *args, **kwargs):
            self.steps = -1  # LambdaLR performs an initial step in its constructor
            super().__init__(*args, **kwargs)

        def step(self, *args, **kwargs):
            self.steps += 1
            return super().step(*args, **kwargs)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8) * 0.1), batch_size=2,
        shuffle=False)
    optimizer = CountingAdam(model.parameters(), lr=1e-3)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0)

    expected = {"lr": 1e-3, "weight_decay": 0.0, "beta": 0.25,
                "batch": 4096, "epochs": 1000,
                "codebook_size": (256, 256, 256), "quant_weight": 1.0}
    actual = {"lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
              "beta": trainer.BETA, "batch": trainer.BATCH_SIZE_PER_RANK,
              "epochs": trainer.EPOCHS,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE),
              "quant_weight": 1.0}
    parameter_errors = {key: 0.0 if actual[key] == expected[key] else 1.0
                        for key in expected}
    payload = {
        "poincare_ops_error": poincare_error,
        "quantizer_forward_error": quant_error,
        "quantizer_grad_finite": bool(quant_grad_ok),
        "residual_recursion_error": recursion_error,
        "loss_weights_error": loss_error,
        "sigma2_match": sigma2_match,
        "diagnostics": live,
        "optimizer_steps": float(optimizer.steps),
        "scheduler_steps": float(scheduler.steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "parameter_errors": parameter_errors,
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("poincare_ops_error", "quantizer_forward_error",
                       "quantizer_grad_finite", "residual_recursion_error",
                       "loss_weights_error", "sigma2_match", "optimizer_steps",
                       "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
