"""Issue #854 independent paper-path metrics for the HG-Rec v2 alignment."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_hgrec3_rq"
sys.path.insert(0, str(TREE))

import train_rqvae as trainer  # noqa: E402
from hyper_rq import CURVATURE, _ball, _log0, _squared_poincare  # noqa: E402
from losses import build_loss  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue854"


def config(dim=8, levels=3, blocks=4, hidden=8):
    sizes = (8, 16, 32)
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=levels, codebook_size=sizes,
                           codebook_dim=dim, dropout=0.0, beta=0.5, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=-1.0, sk_iters=-1)


def paper_squared_poincare(p, q, c=1.0):
    p2 = p.pow(2).sum(-1).clamp(max=1 - 1e-6)
    q2 = q.pow(2).sum(-1).clamp(max=1 - 1e-6)
    diff = (p - q).pow(2).sum(-1).clamp_min(1e-30).sqrt()
    denom = ((1 - c * p2) * (1 - c * q2)).clamp_min(1e-8).sqrt()
    d = (2.0 / math.sqrt(c)) * torch.asinh(math.sqrt(c) * diff / denom)
    return d * d


def build_tiny(seed=854):
    torch.manual_seed(seed)
    model = RQVAE(config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def main() -> None:
    x = torch.randn(64, 8) * 0.3
    ball = _ball(x)
    ball_log_error = float((_log0(ball) - x).abs().max())

    torch.manual_seed(7)
    p, q = _ball(torch.randn(16, 8) * 0.2), _ball(torch.randn(16, 8) * 0.2)
    distance_error = float((_squared_poincare(p, q).flatten()
                            - paper_squared_poincare(p, q).flatten()).abs().max())

    model = build_tiny()
    latent = model.encoder(x)
    _, parts, _, _ = model.rq(latent)
    criterion = build_loss(model.config)
    reconstructed = model.decoder(model.rq(latent)[0])
    total, components = criterion(reconstructed, x, parts)
    expected_quant = sum(book + float(model.config.beta) * commit for commit, book in parts)
    quantization_error = abs(float(components["quantization"]) - float(expected_quant))

    zero = torch.zeros(4, 8)
    ball_zero = _ball(zero, radial_scale=1.0).clone().requires_grad_(True)
    zero_distance = _squared_poincare(ball_zero, ball_zero)
    (grad,) = torch.autograd.grad(zero_distance.sum(), ball_zero)
    coincident_grace = {"max_distance": float(zero_distance.abs().max()),
                        "grad_finite": bool(torch.isfinite(grad).all()),
                        "grad_max": float(grad.abs().max())}

    sizes = [tuple(layer.get_code_embs().shape) for layer in model.rq.vq_layers]

    steps = 0
    scheduler_steps = 0

    class Counting(torch.optim.AdamW):
        def step(self, *args, **kwargs):
            nonlocal steps
            steps += 1
            return super().step(*args, **kwargs)

    class CountingScheduler(torch.optim.lr_scheduler.LambdaLR):
        def step(self, *args, **kwargs):
            nonlocal scheduler_steps
            scheduler_steps += 1
            return super().step(*args, **kwargs)

    optimizer = Counting(model.parameters(), lr=1e-3)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    scheduler_steps = 0  # LambdaLR steps once while constructing; count only train_epoch
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)
    stats = trainer.train_epoch(model, loader, optimizer, scheduler,
                                torch.device("cpu"), 0.0)

    expected = {
        "lr": 0.001, "weight_decay": 0.0, "beta": 0.5, "optimizer": "AdamW",
        "codebook_size": (64, 128, 256), "curvature": 1.0,
        "batch_size_per_rank": 4096, "single_card_batch": 4096,
    }
    actual = {
        "lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY, "beta": trainer.BETA,
        "optimizer": trainer.OPTIMIZER, "codebook_size": tuple(trainer.CODEBOOK_SIZE),
        "curvature": CURVATURE, "batch_size_per_rank": trainer.BATCH_SIZE_PER_RANK,
        "single_card_batch": trainer.SINGLE_CARD_BATCH,
    }
    parameter_errors = {key: 0.0 if actual[key] == expected[key] else 1.0 for key in expected}

    scale = json.loads((OUT / "scale_audit.json").read_text())
    sentinel = json.loads((OUT / "dynamics_sentinel.json").read_text())
    payload = {
        "ball_log_error": ball_log_error,
        "poincare_distance_error": distance_error,
        "quantization_error": quantization_error,
        "coincident_grace": coincident_grace,
        "codebook_shapes": sizes,
        "optimizer_steps": float(steps),
        "scheduler_steps": float(scheduler_steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "parameter_errors": parameter_errors,
        "scale_audit": {"steps_per_epoch": scale["steps_per_epoch"],
                        "collision_after_1_epoch": scale["collision_after_1_epoch"]},
        "reload": sentinel["metrics"]["reload_differing_items"],
        "sentinel_metrics": sentinel["metrics"],
        "sentinel_epochs": sentinel["epochs"],
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("ball_log_error", "poincare_distance_error", "quantization_error",
                       "coincident_grace", "codebook_shapes", "optimizer_steps",
                       "scheduler_steps", "epoch_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
