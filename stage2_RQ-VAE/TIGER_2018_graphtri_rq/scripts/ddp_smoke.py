"""Four-rank gloo smoke for the first-level triangle bias (no GPU needed)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import graphtri as G  # noqa: E402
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
    model = DDP(raw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(16, 8, generator=torch.Generator().manual_seed(42))
    tau = np.linspace(0.0, 1.0, 16)
    mask = np.ones(16, dtype=bool)
    bias = G.compute_code_bias(raw, x, np.arange(16), tau, mask, 0.01, 0.5)
    raw.set_assignment_bias(bias)
    reconstructed, quant_loss, _, _, _ = model(x, return_quantized=True)
    loss = reconstructed.square().mean() + quant_loss
    loss.backward()
    optimizer.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP smoke loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d bias_l1=%.8f loss=%.8f" % (
            world, float(bias.abs().sum()), float(loss.detach())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
