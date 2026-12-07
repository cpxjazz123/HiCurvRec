"""Issue #874 independent paper-path metrics for the R3-VAE alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_r3_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import r3  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue874"


def config(dim=8):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=4, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2)


def build_tiny(seed=874):
    torch.manual_seed(seed)
    model = RQVAE(config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def main() -> None:
    torch.manual_seed(0)
    z = torch.randn(4, 8)
    ref = torch.randn(8)
    alpha, residual, base = r3.reference_projection(z, ref)
    expected_alpha = (z * ref).sum(-1, keepdim=True) / ref.pow(2).sum()
    projection_error = float((alpha - expected_alpha).abs().max()) + float(
        (residual - (z - expected_alpha * ref)).abs().max())

    codes = torch.randn(16, 8)
    _, weights = r3.rating_weights(z, codes)
    expected_weights = torch.softmax(
        F.normalize(z, dim=-1) @ F.normalize(codes, dim=-1).t(), dim=-1)
    rating_error = float((weights - expected_weights).abs().max())
    top_weights, top_indices = torch.topk(weights, 4, dim=-1)
    expected_topk = (top_weights.unsqueeze(-1) * codes[top_indices]).sum(dim=1)
    topk_error = float((r3.mix_topk(weights, codes) - expected_topk).abs().max())

    q = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    p = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]])
    cluster = torch.tensor([0, 0, 1, 1])
    sc = r3.semantic_cohesion(q, cluster)
    pd = r3.preference_discrimination(p, cluster)
    sc_ref = ((F.normalize(q[:2], dim=-1) @ F.normalize(q[:2], dim=-1).t())[0, 1]
              + (F.normalize(q[2:], dim=-1) @ F.normalize(q[2:], dim=-1).t())[0, 1]) / 2
    p0 = F.normalize(p[:2].mean(0), dim=-1)
    p1 = F.normalize(p[2:].mean(0), dim=-1)
    pd_ref = torch.log(torch.exp(-2.0 * (1.0 - p0 @ p1)))
    metric_error = float((sc - sc_ref).abs()) + float((pd - pd_ref).abs())

    model = build_tiny()
    x = torch.randn(12, 8)
    reconstructed, metric, _, tokens = model(x)
    reconstruction = r3.reconstruction_loss(reconstructed, x)
    expected_recon = (reconstructed - x).square().sum(-1).mean()
    reconstruction_error = float((reconstruction - expected_recon).abs())

    live = diagnostics.codebook_diagnostics(model, x)
    sigma2 = float(model.encoder(x).var(dim=0, unbiased=False).mean())
    sigma_match = abs(live["sigma2"] - sigma2)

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

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)
    optimizer = Counting(model.parameters(), lr=5e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    scheduler_steps = 0
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0)

    expected = {
        "lr": 5e-4, "weight_decay": 1e-5, "lambda": 0.01, "top_k": 4,
        "batch": 4096, "epochs": 1000, "codebook_size": (256, 256, 256),
    }
    actual = {
        "lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
        "lambda": r3.LAMBDA_METRIC, "top_k": r3.TOP_K,
        "batch": trainer.BATCH_SIZE_PER_RANK, "epochs": trainer.EPOCHS,
        "codebook_size": tuple(trainer.CODEBOOK_SIZE),
    }
    parameter_errors = {key: 0.0 if actual[key] == expected[key] else 1.0 for key in expected}

    scale = json.loads((OUT / "scale_audit.json").read_text())
    sentinel = json.loads((OUT / "dynamics_sentinel.json").read_text())
    payload = {
        "reference_projection_error": projection_error,
        "rating_weights_error": rating_error,
        "mix_topk_error": topk_error,
        "sc_pd_error": metric_error,
        "reconstruction_error": reconstruction_error,
        "sigma2_match": sigma_match,
        "diagnostics": live,
        "optimizer_steps": float(steps),
        "scheduler_steps": float(scheduler_steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "parameter_errors": parameter_errors,
        "scale_audit": {"steps_per_epoch": scale["steps_per_epoch"],
                        "collision_after_1_epoch": scale["collision_after_1_epoch"],
                        "losses": scale["losses"],
                        "grad_norm_share": scale["grad_norm_share"]},
        "reload": sentinel["reload_differing_items"],
        "sentinel": {"epochs": sentinel["epochs"], "metrics": sentinel["metrics"]},
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("reference_projection_error", "rating_weights_error",
                       "mix_topk_error", "sc_pd_error", "reconstruction_error",
                       "sigma2_match", "optimizer_steps", "scheduler_steps",
                       "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
