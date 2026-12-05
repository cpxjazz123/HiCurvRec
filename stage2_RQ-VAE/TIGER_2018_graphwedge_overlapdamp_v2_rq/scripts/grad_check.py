"""Gradient pathway check for OverlapDampedCurvKernelRQ v2.

Verifies the target hash binding, a real RQ-VAE forward/backward with a nonzero
encoder gradient from the graph-coordinate loss, and the curvdiff curvature
gradcheck. Prints JSON and exits non-zero on failure.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
SOURCE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_DIR))
import train_rqvae as trainer
import curvdiff as CD
from model import RQVAE

def main():
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    failures = []
    identity = trainer.CK.load_identity()
    if Path(identity["target_path"]) != trainer.WEDGE_TARGET:
        failures.append("target identity path mismatch")
    if trainer._sha256_file(trainer.WEDGE_TARGET) != trainer.CK.TARGET_SHA256:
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
    target = trainer.GREC.WedgeTarget(trainer.WEDGE_TARGET)
    coords, valid = target.tensors(device)
    head = trainer.build_readout(trainer.CODEBOOK_DIM, trainer.GRAPH_COORD_DIM).to(device)
    model.train()
    reconstructed, quant_loss, _, _, quantized = model(batch, return_quantized=True)
    base_loss, _ = model.compute_loss(batch, reconstructed, quant_loss)
    rows = torch.arange(len(ids[:trainer.BATCH_SIZE_PER_RANK]), device=device)
    coord_loss = trainer.graph_coordinate_loss(head, quantized, coords[ids[:len(rows)]], valid[ids[:len(rows)]])
    loss = base_loss + coord_loss
    loss.backward()
    enc = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    head_grad = [p.grad for p in head.parameters() if p.grad is not None]
    if not enc or sum(float(g.abs().sum()) for g in enc) == 0:
        failures.append("encoder gradient is zero")
    if not head_grad or sum(float(g.abs().sum()) for g in head_grad) == 0:
        failures.append("readout gradient is zero")
    alpha = torch.tensor([0.31, -0.27, 0.77, 0.12], dtype=torch.float64, requires_grad=True)
    u = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    v = torch.randn(7, CD.RANK, dtype=torch.float64) * 0.2
    scales = torch.tensor([0.82, 0.99, 1.01, 0.97], dtype=torch.float64)
    if not torch.autograd.gradcheck(lambda a: CD.manifold_distance(u, v, CD.curvature(a), scales).sum(),
                                    (alpha,), eps=1e-6, atol=1e-4, rtol=1e-3):
        failures.append("curvdiff curvature gradcheck failed")
    report = {"device": str(device), "target_sha256": trainer.CK.TARGET_SHA256,
              "coord_loss": float(coord_loss.detach()), "encoder_grad": float(sum(g.abs().sum() for g in enc)),
              "readout_grad": float(sum(g.abs().sum() for g in head_grad)),
              "failures": failures}
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
