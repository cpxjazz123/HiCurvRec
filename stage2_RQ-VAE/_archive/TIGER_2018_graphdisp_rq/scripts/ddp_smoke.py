"""Four-rank gloo smoke for stratified L1 codebook initialization."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphdisp as G  # noqa: E402
from model import RQVAE  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False,
                          sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        features = raw.encoder(x).numpy().astype(np.float64)
    signal = np.linspace(0.0, 1.0, len(features))
    valid = np.ones(len(features), dtype=bool)
    centers, meta = G.stratified_centers(features, signal, valid, n_clusters=8)
    raw.init_codebook(x, first_centers=torch.from_numpy(centers))
    model = DDP(raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    reconstructed, quant_loss, _, _, _ = model(x, return_quantized=True)
    loss = reconstructed.square().mean() + quant_loss
    loss.backward()
    optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP smoke loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f mode=%s" % (world, float(loss.detach()), meta["mode"]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
