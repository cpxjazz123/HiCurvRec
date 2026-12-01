"""Issue #369 gradient pathway check.

Asserts the coarse-code two-hop term is wired end to end on real data: finite KL,
non-zero gradient on the encoder and the first-layer codebook, zero gradient on the
second/third codebooks, an untouched public RQ objective, and the delayed ramp.
Prints JSON; exits non-zero on FAIL.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_DIR))

import train_rqvae as trainer  # noqa: E402
from hop2diff import TwoHopDiffusion  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    report: dict[str, object] = {"device": str(device)}
    failures: list[str] = []

    ramp = {str(epoch): trainer.behavior_weight(epoch) for epoch in (1, 500, 750, 1000)}
    report["ramp_samples"] = ramp
    if ramp["1"] != 0.0 or ramp["500"] != 0.0:
        failures.append("supervision is nonzero before the ramp starts")
    if abs(ramp["1000"] - trainer.BEHAVIOR_WEIGHT_MAX) > 1e-9:
        failures.append("supervision does not reach its max at the final epoch")

    trainer.set_seed(trainer.SEED)
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    train_frame = pd.read_parquet(trainer.TRAIN_FILE, columns=["seen_history", "target"])
    train_ids = np.unique(train_frame["target"].to_numpy(dtype=np.int64))
    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]

    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    trainer.initialize_tiger_weights(model)
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    with torch.no_grad():
        model.init_codebook(train_embeddings.to(device))

    item_batch = train_embeddings[: trainer.BATCH_SIZE_PER_RANK].to(device)
    reconstructed, quant_loss, _, _ = model(item_batch)
    base_loss, recon_loss = model.compute_loss(item_batch, reconstructed, quant_loss)
    report["base_loss"] = float(base_loss.detach())
    report["recon_loss"] = float(recon_loss.detach())
    if not base_loss.requires_grad or base_loss.grad_fn is None:
        failures.append("public objective lost its autograd graph")

    pairs = trainer.TransitionPairs(train_frame).pairs[: trainer.PAIR_BATCH_SIZE_PER_RANK]
    anchors = pairs[:, 0].to(device)
    diffusion = TwoHopDiffusion(trainer.REPO_ROOT, all_embeddings, device)
    loss, stats = diffusion.loss(model, anchors, weight=trainer.BEHAVIOR_WEIGHT_MAX)
    report.update(stats)
    if not torch.isfinite(loss):
        failures.append("two-hop KL is non-finite")
    if stats["twohop_valid_rows"] <= 0:
        failures.append("no valid support row in the probe batch")
    loss.backward()
    encoder = [p for p in model.encoder.parameters() if p.grad is not None
               and float(p.grad.abs().sum()) > 0.0]
    report["encoder_grad_parameters"] = len(encoder)
    if not encoder:
        failures.append("encoder received no gradient from the two-hop KL")
    first = model.rq.vq_layers[0].get_code_embs().grad
    report["first_codebook_grad"] = None if first is None else float(first.abs().sum())
    if first is None or float(first.abs().sum()) <= 0.0:
        failures.append("first-layer codebook received no gradient")
    for level in (1, 2):
        other = model.rq.vq_layers[level].get_code_embs().grad
        value = 0.0 if other is None else float(other.abs().sum())
        report[f"codebook_{level}_grad"] = value
        if value != 0.0:
            failures.append(f"codebook {level} received a gradient from the coarse term")

    report["failures"] = failures
    report["status"] = "PASS" if not failures else "FAIL"
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
