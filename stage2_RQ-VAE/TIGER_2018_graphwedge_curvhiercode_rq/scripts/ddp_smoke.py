"""Four-rank gloo smoke for the issue #595 hierarchical codebook path."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import curvhiercode as CHC  # noqa: E402
from model import RQVAE  # noqa: E402
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402

def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 32)
    model = DDP(raw)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(42))
    reconstructed, quant, _, _, quantized, vectors = model(
        x, return_quantized=True, return_code_vectors=True)
    target = torch.randn(32, 32, generator=torch.Generator().manual_seed(7))
    valid = torch.ones(32, dtype=torch.bool)
    weights = CHC.prefix_weights([0.3, 0.1, 0.2, 0.0])
    coord = graph_coordinate_loss(head, quantized, target, valid, weight=1.0)
    cb = CHC.hierarchical_codebook_loss(head, *vectors, target, valid, weights)
    loss = reconstructed.square().mean() + quant + 0.02 * (coord + cb)
    loss.backward()
    for p in head.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP hierarchical loss")
    dist.barrier()
    for parameter in [model.module.rq.vq_layers[i].embed.weight for i in range(3)] + [head.weight, head.bias]:
        gathered = [torch.empty_like(parameter) for _ in range(world)]
        dist.all_gather(gathered, parameter.detach())
        if any(not torch.equal(gathered[0], other) for other in gathered[1:]):
            raise RuntimeError("rank parameters diverged")
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f cb=%.8f" %
              (world, float(loss.detach()), float(coord.detach()), float(cb.detach())))
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
