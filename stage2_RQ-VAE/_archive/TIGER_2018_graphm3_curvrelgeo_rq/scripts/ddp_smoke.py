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
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=32)
    teacher = torch.randn(64, 32, generator=torch.Generator().manual_seed(11))
    relgeo = __import__("curv_relgeo").CurvRelGeoModule([-0.4, 0.3, 0.0, 0.5], teacher,
        torch.ones(64, dtype=torch.bool), torch.ones(4))
    head = build_readout(32, 32)
    model = DDP(raw)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()) + list(relgeo.parameters()), lr=1e-3)
    x = torch.randn(32, 32, generator=torch.Generator().manual_seed(42))
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    target = torch.zeros(32, 32)
    valid = torch.ones(32, dtype=torch.bool)
    coord = graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    rel = relgeo(quantized, torch.arange(32), valid)
    loss = reconstructed.square().mean() + quant + 0.02 * (coord + rel)
    loss.backward()
    for p in list(head.parameters()) + [relgeo.raw_c]:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP coordinate loss")
    dist.barrier()
    for parameter in [relgeo.raw_c, head.weight, head.bias] + [model.module.rq.vq_layers[i].embed.weight for i in range(3)]:
        gathered = [torch.empty_like(parameter) for _ in range(world)]
        dist.all_gather(gathered, parameter.detach())
        if any(not torch.equal(gathered[0], other) for other in gathered[1:]):
            raise RuntimeError("rank parameters diverged")
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f rel=%.8f" %
              (world, float(loss.detach()), float(coord.detach()), float(rel.detach())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
