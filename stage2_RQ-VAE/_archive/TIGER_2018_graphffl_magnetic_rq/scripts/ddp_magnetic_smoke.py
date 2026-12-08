"""Four-rank gloo smoke for the issue #706 magnetic target and gate."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from scipy import sparse
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE, magnetic  # noqa: E402
from graphcoord import build_readout, graph_coordinate_loss  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(706)
    rows = [0, 1, 2, 2, 3, 4, 5, 6, 6, 7]
    cols = [1, 2, 0, 3, 4, 5, 2, 7, 8, 9]
    graph = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(10, 10))
    if rank == 0:
        raw = magnetic.magnetic_embedding(graph)
    else:
        raw = np.empty((10, 32), dtype=np.float32)
    coords = torch.from_numpy(np.ascontiguousarray(raw))
    dist.broadcast(coords, 0)

    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw_model = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 32)
    theta_a = torch.nn.Parameter(torch.tensor(0.5))
    theta_c = torch.nn.Parameter(torch.tensor(0.0))
    model = DDP(raw_model)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()) + [theta_a, theta_c], lr=1e-3)
    x = torch.randn(32, 8, generator=torch.Generator().manual_seed(706))
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    target0 = torch.zeros(32, 32)
    coords_batch = coords[torch.arange(32) % coords.shape[0]]
    alpha = magnetic.alpha_clamp_straight(theta_a)
    c = magnetic.curvature_from_theta(theta_c)
    target = magnetic.mixed_target(target0, coords_batch, c, alpha)
    valid = torch.ones(32, dtype=torch.bool)
    coord = graph_coordinate_loss(head, quantized, target, valid, weight=0.02)
    loss = reconstructed.square().mean() + quant + coord
    loss.backward()
    for p in list(head.parameters()) + [theta_a, theta_c]:
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world
    opt.step()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP magnetic loss")
    if float(magnetic.alpha_clamp_straight(theta_a).detach()) == 0.0:
        raise RuntimeError("gate stayed at zero")
    if float(magnetic.curvature_from_theta(theta_c).detach()) == 0.0:
        raise RuntimeError("curvature stayed at zero")
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f alpha=%.6f c=%.6f" %
              (world, float(loss.detach()), float(coord.detach()),
               float(magnetic.alpha_clamp_straight(theta_a).detach()),
               float(magnetic.curvature_from_theta(theta_c).detach())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
