"""Gradient/target wiring check for SphericalCurvQuantRQ (issue #675)."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_DIR))
import train_rqvae as trainer
from model import RQVAE


def main() -> None:
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    failures = []
    trainer.set_seed(trainer.SEED)
    embeddings = trainer.load_embeddings(trainer.EMBEDDING_FILE)
    frame = pd.read_parquet(trainer.TRAIN_FILE, columns=["seen_history", "target"])
    ids = np.unique(frame["target"].to_numpy(dtype=np.int64))
    model = RQVAE(trainer._tokenizer_config(), in_dim=embeddings.shape[1]).to(device)
    trainer.initialize_tiger_weights(model)
    model.eval()
    for layer in model.rq.vq_layers:
        layer._skip_ddp_reduce = True
    with torch.no_grad():
        model.init_codebook(torch.from_numpy(embeddings)[torch.from_numpy(ids)].to(device))
    batch_ids = torch.from_numpy(ids[:trainer.BATCH_SIZE_PER_RANK].astype(np.int64))
    batch = torch.from_numpy(embeddings)[batch_ids].to(device)
    target = trainer.GraphTarget(trainer.MOTIF_TARGET)
    coords_full, valid_full = target.tensors(device)
    coords = coords_full[batch_ids.to(device)]
    valid = valid_full[batch_ids.to(device)]
    head = trainer.build_readout(trainer.CODEBOOK_DIM, trainer.GRAPH_COORD_DIM).to(device)
    _, quant, _, _, quantized = model(batch, return_quantized=True)
    coord_loss = trainer.graph_coordinate_loss(head, quantized, coords, valid, weight=1.0)
    loss = coord_loss + quant
    loss.backward()
    params = dict(model.named_parameters())
    enc = sum(float(p.grad.abs().sum()) for n, p in params.items()
              if n.startswith("encoder.") and p.grad is not None)
    cb = sum(float(p.grad.abs().sum()) for n, p in params.items()
             if n.startswith("rq.") and p.grad is not None)
    head_grad = sum(float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None)
    if enc <= 0:
        failures.append("encoder gradient is zero")
    if cb <= 0:
        failures.append("codebook gradient is zero")
    if head_grad <= 0:
        failures.append("readout gradient is zero")
    print(json.dumps({
        "device": str(device), "c": trainer.SPHERICAL_C,
        "coord_loss": float(loss.detach()), "encoder_grad": enc,
        "codebook_grad": cb, "readout_grad": head_grad, "failures": failures,
    }, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
