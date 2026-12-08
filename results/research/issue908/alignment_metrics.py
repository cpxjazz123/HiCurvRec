"""Issue #908 independent paper-path checks for SDQ-VAE."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_sdq_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from losses.reconstruction import reconstruction_loss  # noqa: E402
from model.model import RQVAE  # noqa: E402
from model.sdq import SDQQuantizer, build_knn_graph  # noqa: E402

OUT = REPO / "results/research/issue908"


def features():
    torch.manual_seed(908)
    x = torch.randn(64, 8)
    x = x - x.mean(0, keepdim=True)
    return F.normalize(x, dim=-1)


def tiny_model():
    cfg = SimpleNamespace(hidden_sizes=(8,), codebook_num=2, codebook_size=(8, 8),
                          codebook_dim=4, dropout=0.0, beta=1.0, vq_type="sdq",
                          ema_decay=0.99, sk_epsilon=0.0, sk_iters=0)
    model = RQVAE(cfg, in_dim=8, graph_features=features())
    model.init_codebook(features(), torch.arange(64))
    return model


def main() -> None:
    a = torch.randn(12, 8)
    b = torch.randn(12, 8)
    recon = reconstruction_loss(a, b)
    recon_ref = F.mse_loss(a, b, reduction="sum") / len(a)
    reconstruction_error = float((recon - recon_ref).abs())

    edge_index, weight = build_knn_graph(features(), k=3)
    pairs = set(map(tuple, edge_index.t().tolist()))
    graph_ok = (all((i, i) in pairs for i in range(64))
                and all((j, i) in pairs for i, j in pairs)
                and weight.shape[0] == edge_index.shape[1])

    model = tiny_model()
    model.train()
    batch = features()[:6]
    ids = torch.arange(6)
    reconstructed, quant, unused, tokens = model(batch, ids)
    total_ok = torch.isfinite(reconstructed).all() and torch.isfinite(quant).all()
    total_ok = total_ok and tokens.shape == (6, 2) and reconstructed.shape == batch.shape
    loss = reconstruction_loss(reconstructed, batch) + quant
    loss.backward()
    grad_ok = (model.encoder.mlp[1].weight.grad is not None
               and torch.isfinite(model.encoder.mlp[1].weight.grad).all().item()
               and model.rq.codebooks[0].weight.grad is not None)


    live = diagnostics.codebook_diagnostics(model, features())
    sigma2 = float(model.encoder(features()).var(dim=0, unbiased=False).mean())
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
        torch.utils.data.TensorDataset(features()[:6], torch.arange(6)),
        batch_size=2, shuffle=False)
    optimizer = CountingAdamW(model.parameters(), lr=5e-4)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    stats = trainer.train_epoch(model, loader, torch.device("cpu"), optimizer,
                                scheduler, 0.0)

    expected = {"lr": 5e-4, "weight_decay": 0.0, "commit_weight": 1.0,
                "batch": 4096, "epochs": 1000, "codebook_size": (256, 256, 256)}
    actual = {"lr": trainer.LR, "weight_decay": trainer.WEIGHT_DECAY,
              "commit_weight": trainer.BETA, "batch": trainer.BATCH_SIZE_PER_RANK,
              "epochs": trainer.EPOCHS,
              "codebook_size": tuple(trainer.CODEBOOK_SIZE)}
    payload = {
        "reconstruction_error": reconstruction_error,
        "graph_symmetry_self_loops": bool(graph_ok),
        "forward_grad_finite": bool(total_ok and grad_ok),
        "commit_weight": trainer.BETA,
        "quantization_value": float(quant.detach()),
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
                      ("reconstruction_error", "graph_symmetry_self_loops",
                       "forward_grad_finite", "sigma2_match", "optimizer_steps",
                       "scheduler_steps", "parameter_errors")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
