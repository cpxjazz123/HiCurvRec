#!/usr/bin/env python3
"""Real-model, real-batch gradient check for the MotifGraphSID readout."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import train_rqvae as T  # noqa: E402
from model import RQVAE  # noqa: E402
from motifgraphsid import build_readout, structure_distillation_loss  # noqa: E402


def main() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    T.set_seed(T.SEED)
    embeddings = T.load_embeddings(T.EMBEDDING_FILE)
    frame = pd.read_parquet(T.TRAIN_FILE)
    train_ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    all_embeddings = torch.from_numpy(embeddings)
    train_embeddings = all_embeddings[torch.from_numpy(train_ids)]
    model = RQVAE(T._tokenizer_config(), in_dim=embeddings.shape[1], distance=T.DISTANCE).to(device)
    T.initialize_tiger_weights(model)
    model.eval()
    with torch.no_grad():
        if device.type == "cuda":
            # Fit the real codebooks on the real item table; keep it deterministic.
            model.init_codebook(train_embeddings.to(device))
        else:
            model.init_codebook(train_embeddings.to(device))
    rows = min(T.BATCH_SIZE_PER_RANK, len(train_ids))
    batch = train_embeddings[:rows].to(device)
    ids = torch.from_numpy(train_ids[:rows].astype(np.int64)).to(device)

    # The target path may be unavailable before the builder is run; in that
    # case use deterministic synthetic unit coordinates for the gradient check.
    target_path = Path(T.MOTIF_TARGET)
    if target_path.is_file():
        target = T.MotifTarget(target_path)
        coords, valid = target.tensors(device)
        target_batch, valid_batch = coords[ids], valid[ids]
        target_source = str(target_path)
    else:
        torch.manual_seed(T.SEED)
        target_batch = torch.nn.functional.normalize(
            torch.randn(rows, T.STRUCTURE_COORD_DIM, device=device), dim=-1
        )
        valid_batch = torch.ones(rows, dtype=torch.bool, device=device)
        target_batch[::7] = 0.0
        valid_batch[::7] = False
        target_source = "synthetic_prebuild"

    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    try:
        reconstructed, quant_parts, _, _, quantized = model(batch, return_quantized=True)
        rq_loss, components = T.CRITERION(reconstructed, batch, quant_parts)
        head = build_readout(T.CODEBOOK_DIM, T.STRUCTURE_COORD_DIM).to(device)
        aux = structure_distillation_loss(
            head, quantized, target_batch, valid_batch,
            weight=T.STRUCTURE_WEIGHT, delta=T.STRUCTURE_HUBER_DELTA,
        )
        total = rq_loss + aux
        if not bool(torch.isfinite(total)):
            raise RuntimeError("non-finite gradient-check loss")
        total.backward()
        encoder_grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
        head_grads = [p.grad for p in head.parameters() if p.grad is not None]
        report = {
            "device": str(device),
            "rows": int(rows),
            "target_source": target_source,
            "rq_loss": float(rq_loss.detach()),
            "recon_loss": float(components["reconstruction"].detach()),
            "structure_loss": float(aux.detach()),
            "total_loss": float(total.detach()),
            "encoder_grad_params": len(encoder_grads),
            "encoder_grad_nonzero": any(float(g.abs().sum()) > 0 for g in encoder_grads),
            "head_grad_params": len(head_grads),
            "head_grad_nonzero": any(float(g.abs().sum()) > 0 for g in head_grads),
            "all_finite": bool(all(torch.isfinite(g).all() for g in encoder_grads + head_grads)),
        }
        print(json.dumps(report, indent=2), flush=True)
        if not report["encoder_grad_nonzero"] or not report["head_grad_nonzero"] or not report["all_finite"]:
            raise SystemExit(1)
    finally:
        for layer in model.rq.vq_layers:
            layer._skip_ddp_reduce = False


if __name__ == "__main__":
    main()
