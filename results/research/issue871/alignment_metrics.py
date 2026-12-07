"""Issue #871 independent paper-path metrics for the Guided SID alignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_guided_rq"
sys.path.insert(0, str(TREE))

import diagnostics  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from losses.quantization import quantization_total  # noqa: E402
from model import RQVAE  # noqa: E402

OUT = REPO / "results/research/issue871"
BUCKETS = REPO / "results/research/issue354/guided_sid_buckets.npz"


def config(dim=8):
    return SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                           codebook_dim=dim, dropout=0.0, beta=0.25, vq_type="vq",
                           ema_decay=0.99, fix_code_embs=False,
                           sk_epsilon=0.003, sk_iters=2)


def build_tiny(seed=871):
    torch.manual_seed(seed)
    model = RQVAE(config(), in_dim=8)
    model.init_codebook(torch.randn(64, 8), torch.randint(0, 8, (64,)))
    return model


def main() -> None:
    model = build_tiny()
    x = torch.randn(64, 8) * 0.1
    buckets = torch.randint(0, 8, (64,))
    reconstructed, parts, _, tokens = model(x, first_codes=buckets)
    guided_error = int((tokens[:, 0] != buckets).sum())
    # The guided codebook row is learnable: the reconstruction path must reach it.
    criterion = trainer.CRITERION
    loss, components = criterion(reconstructed, x, parts)
    first_table = model.rq.vq_layers[0].get_code_embs()
    (grad,) = torch.autograd.grad(components["reconstruction"], first_table,
                                  retain_graph=True, allow_unused=True)
    guided_code_grad = float(grad.norm()) if grad is not None else 0.0

    # The residual levels are the ordinary argmin chain on the residual.
    encoded = model.encoder(x)
    residual = encoded - model.rq.vq_layers[0].get_code_embs()[buckets]
    expected = [buckets]
    for layer in model.rq.vq_layers[1:]:
        idx = torch.argmin(layer._distances(residual), dim=-1)
        expected.append(idx)
        residual = residual - layer.get_code_embs()[idx]
    residual_error = int((tokens[:, 1:] != torch.stack(expected[1:], 1)).sum())
    quantization_error = abs(float(components["quantization"])
                             - float(quantization_total(parts, 0.25)))

    live = diagnostics.codebook_diagnostics(model, x, buckets)
    sigma2 = float(model.encoder(x).var(dim=0, unbiased=False).mean())
    sigma2_match = abs(live["sigma2"] - sigma2)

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
        torch.utils.data.TensorDataset(torch.randn(6, 8), torch.randint(0, 8, (6,))),
        batch_size=2, shuffle=False)
    optimizer = Counting(model.parameters(), lr=1e-3)
    scheduler = CountingScheduler(optimizer, lambda step: 1.0)
    scheduler_steps = 0
    stats = trainer.train_epoch(model, loader, trainer.CRITERION, torch.device("cpu"),
                                optimizer, scheduler, 0.0)

    bucket_data = np.load(BUCKETS, allow_pickle=True)
    buckets_all = bucket_data["buckets"]
    expected = {
        "levels": 3, "codebook_size": (256, 256, 256), "batch": 4096,
        "lr": 1e-3, "weight_decay": 1e-4, "epochs": 1000,
        "paper_levels": 6, "paper_codebook_size": 256,
    }
    actual = {
        "levels": trainer.CODEBOOK_NUM, "codebook_size": tuple(trainer.CODEBOOK_SIZE),
        "batch": trainer.BATCH_SIZE_PER_RANK, "lr": trainer.LR,
        "weight_decay": trainer.WEIGHT_DECAY, "epochs": trainer.EPOCHS,
        "paper_levels": 6, "paper_codebook_size": 256,
    }
    parameter_errors = {key: 0.0 if actual[key] == expected[key] else 1.0 for key in expected}

    scale = json.loads((OUT / "scale_audit.json").read_text())
    sentinel = json.loads((OUT / "dynamics_sentinel.json").read_text())
    payload = {
        "guided_index_error": guided_error,
        "guided_code_grad": guided_code_grad,
        "residual_levels_error": residual_error,
        "quantization_error": quantization_error,
        "sigma2_match": sigma2_match,
        "diagnostics": live,
        "optimizer_steps": float(steps),
        "scheduler_steps": float(scheduler_steps),
        "expected_steps": float(len(loader)),
        "epoch_steps": stats["steps"],
        "first_code_recon_grad": stats["first_code_recon_grad"],
        "parameter_errors": parameter_errors,
        "bucket_stats": {"items": int(len(buckets_all)),
                         "unique_codes": int(len(np.unique(buckets_all))),
                         "codes": int(bucket_data["codes"].shape[0])},
        "scale_audit": {"steps_per_epoch": scale["steps_per_epoch"],
                        "collision_after_1_epoch": scale["collision_after_1_epoch"],
                        "guided_index_matches": scale["guided_index_matches"]},
        "reload": sentinel["reload_differing_items"],
        "sentinel": {"epochs": sentinel["epochs"], "metrics": sentinel["metrics"]},
    }
    (OUT / "alignment_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in
                      ("guided_index_error", "guided_code_grad", "residual_levels_error",
                       "quantization_error", "sigma2_match", "optimizer_steps",
                       "scheduler_steps", "parameter_errors", "bucket_stats")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
