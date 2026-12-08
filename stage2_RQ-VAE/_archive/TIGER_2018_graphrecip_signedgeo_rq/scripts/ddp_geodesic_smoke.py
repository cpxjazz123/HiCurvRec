"""Four-rank gloo smoke for the issue #710 signed geodesic loss."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE, geodesic  # noqa: E402
from graphcoord import build_readout  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(710)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw_model = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 32)
    theta_c = torch.nn.Parameter(torch.zeros(()))
    model = DDP(raw_model)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()) + [theta_c], lr=1e-3)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(710))
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    target = torch.randn(32, 32, generator=torch.Generator().manual_seed(711))
    valid = torch.ones(32, dtype=torch.bool)
    c = geodesic.curvature_from_theta(theta_c)
    coord = geodesic.geodesic_huber_loss(head, quantized, target, valid, c, weight=0.02)
    loss = reconstructed.square().mean() + quant + coord
    loss.backward()
    for p in list(head.parameters()) + [theta_c]:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP geodesic loss")
    if float(geodesic.curvature_from_theta(theta_c).detach()) == 0.0:
        raise RuntimeError("curvature stayed at zero")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f c=%.6f" %
              (world, float(loss.detach()), float(coord.detach()),
               float(geodesic.curvature_from_theta(theta_c).detach())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
