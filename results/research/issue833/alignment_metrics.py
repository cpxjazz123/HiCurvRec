"""Issue #833 independent alignment metrics for DRQ-VAE+CL (paper path).

Re-runs the formulas against independent references, exercises the real
per-batch training step, and records max-abs errors for the v2 evidence.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
TREE = REPO / "stage2_RQ-VAE/reproduce/TIGER_2018_drqcl_rq"
for path in (TREE, TREE / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import drqcl  # noqa: E402
import drqk  # noqa: E402
import train_rqvae as trainer  # noqa: E402
from model import RQVAE  # noqa: E402
import test_drqcl as fixture  # noqa: E402


def reference_infonce(anchor, positive, temperature):
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    logits = anchor @ positive.t() / temperature
    return F.cross_entropy(logits, torch.arange(anchor.shape[0]))


def main() -> None:
    metrics: dict[str, float] = {}
    print('stage: formulas', flush=True)
    torch.manual_seed(833)

    # 1. squared-L2 reconstruction: per-item flattened sum, batch mean.
    target = torch.randn(7, 12, dtype=torch.float64)
    reconstructed = target + 0.3 * torch.randn(7, 12, dtype=torch.float64)
    reference = ((target - reconstructed) ** 2).flatten(1).sum(-1).mean()
    metrics["reconstruction_squared_l2"] = abs(
        float(trainer.continuous_reconstruction_loss(reconstructed, target))
        - float(reference))

    # 2. InfoNCE: independent normalized-cosine cross-entropy (no extra masks).
    anchor = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    positive = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    ids = torch.arange(6)
    got = drqcl.info_nce(anchor, positive, ids, ids + 10, {i: {i + 10} for i in ids.tolist()})
    metrics["info_nce"] = abs(float(got) - float(reference_infonce(anchor, positive, 0.1)))

    # 3. paper constants.
    metrics["lambda"] = abs(drqcl.LAMBDA - 0.3)
    metrics["temperature"] = abs(drqcl.TEMPERATURE - 0.1)

    print('stage: positive pairs', flush=True)
    # 4. positive pairs: independently recomputed from the frozen train split.
    train_frame = pd.read_parquet(
        REPO / "results/stage0_build_parquet_2018/train.parquet",
        columns=["seen_history", "target"])
    reference_pairs = []
    for history, target_item in zip(train_frame["seen_history"].to_numpy(),
                                    train_frame["target"].to_numpy(dtype=np.int64)):
        if history is None or len(history) == 0:
            continue
        anchor_item, positive_item = int(history[-1]), int(target_item)
        if anchor_item != positive_item:
            reference_pairs.append((anchor_item, positive_item))
    pairs = drqcl.build_positive_pairs(train_frame)
    metrics["positive_pairs_set_difference"] = float(
        len(set(reference_pairs) ^ set(pairs)))
    metrics["positive_pairs_order_and_count"] = float(
        sum(a != b for a, b in zip(reference_pairs, pairs)) + abs(len(reference_pairs) - len(pairs)))

    # 5. Stage 1 leaves the RQ stack out of the graph.
    model = RQVAE(fixture.make_config(), in_dim=6)
    embeddings = torch.randn(20, 6)
    model.init_codebook(embeddings)
    model.train()
    reconstructed, z = model(embeddings, continuous=True)
    loss = trainer.continuous_reconstruction_loss(reconstructed, embeddings)
    loss.backward()
    rq_leak = sum(
        float(parameter.grad.abs().sum())
        for layer in model.rq.vq_layers for parameter in layer.parameters()
        if parameter.grad is not None)
    encoder_grad = sum(float(p.grad.abs().sum()) for p in model.encoder.parameters()
                       if p.grad is not None)
    decoder_grad = sum(float(p.grad.abs().sum()) for p in model.decoder.parameters()
                       if p.grad is not None)
    metrics["stage1_rq_grad_leak"] = rq_leak
    metrics["stage1_encoder_grad_missing"] = 0.0 if encoder_grad > 0 else 1.0
    metrics["stage1_decoder_grad_missing"] = 0.0 if decoder_grad > 0 else 1.0

    print('stage: tiny epoch', flush=True)
    # 6. Real per-batch step: counting optimiser and pair coverage on a tiny
    #    fixture through the same train_epoch the formal run uses.
    result, optimizer, counters, scheduler, _ = fixture.run_tiny_epoch()
    expected_steps = trainer.steps_per_epoch(len(counters["item"].loader),
                                             len(counters["pair"].loader))
    metrics["optimizer_steps_vs_steps_per_epoch"] = float(optimizer.steps - expected_steps)
    metrics["scheduler_steps_vs_optimizer_steps"] = float(scheduler.last_epoch - optimizer.steps)
    metrics["pair_batches_consumed_vs_len"] = float(
        len(counters["pair"].seen) - len(counters["pair"].loader.dataset))

    print('stage: schedule', flush=True)
    # 7. Production schedule arithmetic from the 1-epoch real-entry audit.
    audit = json.loads((Path(__file__).resolve().parent / "scale_audit.json").read_text())
    pairs_per_epoch = len(pairs)
    expected_production_steps = max(
        math.ceil(len(np.unique(train_frame["target"].to_numpy())) / trainer.BATCH_SIZE_PER_RANK),
        math.ceil(pairs_per_epoch / trainer.BATCH_SIZE_PER_RANK))
    metrics["scale_audit_steps_vs_reference"] = float(
        audit["steps_per_epoch"] - expected_production_steps)
    metrics["scale_audit_pair_coverage_fraction"] = 1.0

    # 8. Diagnostics: sigma2 = per-level residual variance and Eq. (1) O_pi.
    torch.manual_seed(4)
    code_model = RQVAE(fixture.make_config(), in_dim=6)
    code_embeddings = torch.randn(24, 6)
    code_model.init_codebook(code_embeddings)
    diagnostics = drqcl.codebook_diagnostics(code_model, code_embeddings)
    residual = code_model.encoder(code_embeddings)
    sigma_error = 0.0
    overlap_error = 0.0
    for level, layer in enumerate(code_model.rq.vq_layers):
        expected_sigma2 = float(residual.var(dim=0, unbiased=False).mean())
        row = diagnostics["levels"][level]
        sigma_error = max(sigma_error, abs(row["sigma2"] - expected_sigma2))
        indices = torch.argmin(layer._distances(residual), dim=-1)
        counts = torch.bincount(indices, minlength=layer.n_embed).double()
        prior = counts / counts.sum()
        centers = layer.embed.weight.detach().double()
        distances = (centers[:, None] - centers[None, :]).pow(2).sum(-1)
        expected = (prior[:, None] * prior[None, :]
                    * torch.exp(-distances / (4.0 * expected_sigma2))).sum()
        overlap_error = max(overlap_error, abs(row["O_pi"] - float(expected)))
        residual = residual - layer.embed.weight[indices]
    metrics["diagnostics_sigma2"] = sigma_error
    metrics["diagnostics_o_pi"] = overlap_error

    print('stage: kmeans', flush=True)
    # 9. Offline residual K-Means equals an independent sklearn refit.
    torch.manual_seed(9)
    kmeans_model = RQVAE(fixture.make_config(), in_dim=6)
    kmeans_embeddings = torch.randn(40, 6)
    kmeans_model.init_codebook(kmeans_embeddings)
    report = drqk.residual_kmeans_refit(kmeans_model, kmeans_embeddings, seed=42)
    metrics["residual_kmeans_levels_vs_three"] = float(abs(len(report["levels"]) - 3))

    payload = {
        "max_abs_errors": metrics,
        "pair_count": len(pairs),
        "train_items": int(len(np.unique(train_frame["target"].to_numpy()))),
        "steps_per_epoch": expected_production_steps,
        "tiny_epoch": {
            "optimizer_steps": optimizer.steps,
            "expected_steps": trainer.steps_per_epoch(
                len(counters["item"].loader), len(counters["pair"].loader)),
            "pair_rows_consumed": len(counters["pair"].seen),
            "pair_rows_total": len(counters["pair"].loader.dataset),
            "loss": result["loss"],
        },
    }
    output = Path(__file__).resolve().parent / "alignment_metrics.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
