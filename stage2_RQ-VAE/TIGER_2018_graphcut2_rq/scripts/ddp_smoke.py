"""Four-rank gloo smoke for L2 normalized-cut initialization."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from scipy import sparse

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphcut2 as G  # noqa: E402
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
        encoded = raw.encoder(x)
        residual1 = raw.rq.vq_layers[0].init_codebook(encoded, x.device)
    rows = []
    for left in range(32):
        for right in range(left + 1, 32):
            if (left * 7 + right * 3) % 11 == 0:
                rows.extend(((left, right), (right, left)))
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64),
         ([row[0] for row in rows], [row[1] for row in rows])), shape=(32, 32))
    ids = np.arange(32, dtype=np.int64)
    second, meta = G.build_second_level_centers(
        residual1.detach().numpy(), ids, adjacency, ids, n_clusters=8, threshold=3)
    residual2 = raw.rq.vq_layers[1].init_codebook_from_centers(
        residual1, second, x.device)
    raw.rq.vq_layers[2].init_codebook(residual2, x.device)
    model = DDP(raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    reconstructed, quant_loss, _, _, _ = model(x, return_quantized=True)
    loss = reconstructed.square().mean() + quant_loss
    loss.backward(); optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP smoke loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f mode=%s splits=%d centers=%d" % (
            world, float(loss.detach()), meta["mode"], meta["splits"],
            meta["actual_centers"]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
