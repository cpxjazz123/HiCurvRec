"""Gradient/target wiring check for SimplicialCurvDiffusionRQ (issue #673)."""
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
    identity = trainer.CK.load_identity()
    if Path(identity["target_path"]) != trainer.MOTIF_TARGET:
        failures.append("target identity path mismatch")
    if trainer._sha256_file(trainer.MOTIF_TARGET) != trainer.CK.TARGET_SHA256:
        failures.append("target sha256 mismatch")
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
    batch = torch.from_numpy(embeddings)[torch.from_numpy(ids[:trainer.BATCH_SIZE_PER_RANK])].to(device)
    target = trainer.GraphTarget(trainer.MOTIF_TARGET)
    coords_full, valid_full = target.tensors(device)
    batch_ids = torch.from_numpy(ids[:trainer.BATCH_SIZE_PER_RANK].astype(np.int64)).to(device)
    coords = coords_full[batch_ids]
    valid = valid_full[batch_ids]
    head = trainer.build_readout(trainer.CODEBOOK_DIM, trainer.GRAPH_COORD_DIM).to(device)
    _, quant, _, _, quantized = model(batch, return_quantized=True)
    loss = trainer.graph_coordinate_loss(head, quantized, coords, valid, weight=1.0)
    loss.backward()
    params = dict(model.named_parameters())
    enc = sum(float(p.grad.abs().sum()) for n, p in params.items()
              if n.startswith("encoder.") and p.grad is not None)
    head_grad = sum(float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None)
    if enc <= 0:
        failures.append("encoder gradient is zero")
    if head_grad <= 0:
        failures.append("readout gradient is zero")
    if not torch.isfinite(loss):
        failures.append("coordinate loss is not finite")
    print(json.dumps({
        "device": str(device),
        "target_sha256": identity["target_sha256"],
        "lambda": identity["lambda"],
        "faces": identity["faces"],
        "coord_loss": float(loss.detach()),
        "encoder_grad": enc,
        "readout_grad": head_grad,
        "failures": failures,
    }, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
