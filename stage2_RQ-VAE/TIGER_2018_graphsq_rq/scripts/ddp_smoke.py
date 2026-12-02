"""Four-rank gloo smoke for the issue #485 L2 square-cluster readout."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    head = torch.nn.Linear(8, 1)
    model = DDP(raw)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(42))
    (rec, ql, _, _, quantized, l2_dual, _) = model(
        x, return_quantized=True, return_l2=True)
    sq = torch.nn.functional.huber_loss(head(l2_dual).squeeze(-1), torch.zeros(32))
    loss = rec.square().mean() + ql + 0.01 * sq
    loss.backward()
    for p in head.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP square loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f sq=%.8f" %
              (world, float(loss.detach()), float(sq.detach())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
