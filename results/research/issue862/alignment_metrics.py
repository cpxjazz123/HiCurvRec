"""Issue #862 independent paper-path metrics for the DRQ v2 alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqk_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import drqk  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue862"


def config(dim=8):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(4, 4, 4),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2)


def build_tiny(seed=862):
    torch.manual_seed(seed)
    model = RQVAE(config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8))
    return model


def independent_refit(model, embeddings, seed):
    with torch.no_grad():
        z = model.encoder(embeddings)
    residual = z.clone()
    tables = []
    for level, layer in enumerate(model.rq.vq_layers):
        centers = KMeans(n_clusters=layer.n_embed, n_init=1, random_state=seed + level,
                         max_iter=300).fit(residual.detach().cpu().numpy()).cluster_centers_
        centers_t = torch.tensor(centers, dtype=residual.dtype, device=residual.device)
        tables.append(centers_t)
        idx = torch.cdist(residual, centers_t).argmin(-1)
        residual = residual - centers_t[idx]
    return tables


def main() -> None:
    model = build_tiny()
    embeddings = torch.randn(64, 8) * 0.1
    reconstructed = drqk.continuous_reconstruction(model, embeddings)
    loss = trainer.continuous_reconstruction_loss(reconstructed, embeddings)
    independent = (reconstructed - embeddings).pow(2).flatten(1).sum(-1).mean()
    reconstruction_error = float((loss - independent).abs())

    loss.backward()
    rq_zero_grad = all(
        parameter.grad is None or float(parameter.grad.abs().sum()) == 0.0
        for name, parameter in model.named_parameters() if name.startswith("rq."))

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        z = model.encoder(embeddings)
    report = drqk.residual_kmeans_refit(model, embeddings, seed=42)
    expected_tables = independent_refit(model, embeddings, seed=42)
    # independent_refit re-runs on the same latent; compare its tables with the
    # tables the real refit installed.
    refit_error = 0.0
    for layer, expected in zip(model.rq.vq_layers, expected_tables):
        refit_error = max(refit_error,
                          float((layer.get_code_embs().detach() - expected).abs().max()))

    sigma2 = float(z.var(dim=0, unbiased=False).mean())
    codebook = model.rq.vq_layers[0].get_code_embs()
    counts = torch.bincount(
        torch.cdist(z, codebook).argmin(-1), minlength=codebook.shape[0]).double()
    prior = counts / counts.sum()
    overlap = drqk.overlap_rate(codebook, prior, sigma2)
    dist2 = (codebook[:, None, :] - codebook[None, :, :]).pow(2).sum(-1)
    independent_overlap = (prior[:, None] * prior[None, :]
                           * torch.exp(-dist2 / (4.0 * sigma2))).sum()
    overlap_error = float((overlap - independent_overlap).abs())
    keff_error = float((drqk.effective_codebook_size(codebook, prior, sigma2)
                        - 1.0 / independent_overlap).abs())

    live = diagnostics.codebook_diagnostics(model, embeddings)
    sigma_match = float(abs(live["sigma2"] - sigma2))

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
    scheduler_steps = 0
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(6, 8)), batch_size=2, shuffle=False)
    stats = trainer.train_epoch(model, loader, optimizer, scheduler,
                                torch.device("cpu"), 0.0)

    expected = {
        "batch_size_per_rank": 4096, "lr": 1e-3, "weight_decay": 1e-4,
        "contrastive_weight": 0.0, "schedule_epochs": 1000, "epochs": 1000,
        "codebook_size": (256, 256, 256),
    }
    actual = {
        "batch_size_per_rank": trainer.BATCH_SIZE_PER_RANK, "lr": trainer.LR,
        "weight_decay": trainer.WEIGHT_DECAY, "contrastive_weight": 0.0,
        "schedule_epochs": trainer.SCHEDULE_EPOCHS, "epochs": trainer.EPOCHS,
        "codebook_size": tuple(trainer.CODEBOOK_SIZE),
    }
    parameter_errors = {key: 0.0 if actual[key] == expected[key] else 1.0 for key in expected}

    scale = json.loads((OUT / "scale_audit.json").read_text())
    sentinel = json.loads((OUT / "dynamics_sentinel.json").read_text())
    payload = {
        "reconstruction_error": reconstruction_error,
        "rq_zero_grad": rq_zero_grad,
        "refit_error": refit_error,
        "refit_report": report,
        "overlap_error": overlap_error,
        "keff_error": keff_error,
        "sigma2": sigma2,
        "sigma2_match": sigma_match,
        "diagnostics": live,
        "optimizer_steps": float(steps),
        "scheduler_steps": float(scheduler_steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "rq_audit_zero_grad": stats["rq_zero_grad"],
        "rq_audit_unchanged": stats["rq_unchanged"],
        "parameter_errors": parameter_errors,
        "scale_audit": {"steps_per_epoch": scale["steps_per_epoch"],
                        "collision_after_1_epoch": scale["collision_after_1_epoch"],
                        "rq_zero_grad": scale["rq_zero_grad"],
                        "rq_unchanged": scale["rq_unchanged"]},
        "reload": sentinel["reload_differing_items"],
        "sentinel": {"pre_refit_collision": sentinel["pre_refit_final_collision"],
                     "post_refit": sentinel["post_refit"],
                     "epochs": sentinel["epochs"]},
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("reconstruction_error", "rq_zero_grad", "refit_error",
                       "overlap_error", "keff_error", "sigma2_match",
                       "optimizer_steps", "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
