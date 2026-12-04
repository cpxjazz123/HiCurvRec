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
    reconstructed, quant, _, tokens, quantized = model(
        x, return_quantized=True, curvature_scale=1.0)
    gathered_tokens = [torch.zeros_like(tokens) for _ in range(world)]
    dist.all_gather(gathered_tokens, tokens)
    token_consistent = all(torch.equal(tokens, other) for other in gathered_tokens)
    target = torch.zeros(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    coord = graph_coordinate_loss(head, quantized, target, valid, weight=0.02)
    loss = reconstructed.square().mean() + quant + coord
    loss.backward()
    for p in head.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP curvature loss")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f curvature_scale=1.0 token_consistent=%s" %
              (world, float(loss.detach()), float(coord.detach()), token_consistent))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
