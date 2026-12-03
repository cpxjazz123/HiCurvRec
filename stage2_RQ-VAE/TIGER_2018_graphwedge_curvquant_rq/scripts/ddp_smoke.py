"""Four-rank gloo smoke for the issue #562 endogenous curvature quantizer."""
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
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    head = build_readout(32, 32)
    model = DDP(raw)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(42))
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    target = torch.zeros(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    coord = graph_coordinate_loss(head, quantized, target, valid, weight=0.02)
    loss = reconstructed.square().mean() + quant + coord
    alpha_before = raw.rq.alpha.detach().clone()
    loss.backward()
    for p in head.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP curvature loss")
    alpha_moved = bool((raw.rq.alpha.detach() - alpha_before).abs().max() > 0)
    gathered = [torch.zeros_like(raw.rq.alpha.detach()) for _ in range(world)]
    dist.all_gather(gathered, raw.rq.alpha.detach())
    stacked = torch.stack(gathered)
    alpha_diff = float((stacked.max(0).values - stacked.min(0).values).abs().max())
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f ALPHA_MOVED=%s alpha_max_rank_diff=%.12f" %
              (world, float(loss.detach()), float(coord.detach()), alpha_moved, alpha_diff))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
