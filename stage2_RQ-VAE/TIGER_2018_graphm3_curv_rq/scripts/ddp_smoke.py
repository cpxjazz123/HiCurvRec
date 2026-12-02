"""Four-rank gloo smoke for the issue #488 motif coordinate readout."""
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
from graphcoord import build_readout  # noqa: E402
import graphm3_curv as GM3  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 8)
    model = DDP(raw)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(42))
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    target = torch.zeros(32, 8)
    valid = torch.ones(32, dtype=torch.bool)
    coord = GM3.graph_curv_loss(head, quantized, target, valid, raw.rq.bank, weight=0.02)
    loss = reconstructed.square().mean() + quant + coord
    loss.backward()
    for p in head.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP coordinate loss")
    dist.barrier()
    if rank == 0:
        c = [round(float(v), 6) for v in raw.rq.bank.c().detach().cpu()]
        print("DDP_OK world=%d loss=%.8f coord=%.8f c=%s cg=%.6f" %
              (world, float(loss.detach()), float(coord.detach()), c,
               float(raw.rq.bank.c_graph().detach().cpu())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
