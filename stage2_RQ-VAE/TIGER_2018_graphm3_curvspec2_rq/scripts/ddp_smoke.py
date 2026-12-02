"""Four-rank gloo smoke for the issue #532 curvature/band readout."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from model import RQVAE  # noqa: E402
from curvspec import CurvSpecHead, CURV_WEIGHT, phi  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=32)
    rng = np.random.default_rng(42)
    coords = rng.standard_normal((64, 32))
    head = CurvSpecHead(coords, np.ones(64, dtype=bool),
                         edges=(np.arange(63), np.arange(1, 64)), pairs=256)
    # Rank-dependent start so the broadcast + gradient all-reduce are exercised.
    with torch.no_grad():
        head.alpha.add_(rank * 0.01)
        head.head.weight.add_(rank * 1e-4)
    for parameter in head.parameters():
        dist.broadcast(parameter.data, 0)
    initial = head.head.weight.detach().clone()
    model = DDP(raw)
    opt = torch.optim.AdamW([
        {"params": list(model.parameters()) + list(head.head.parameters()),
         "lr": 1e-3, "weight_decay": 1e-4},
        {"params": [head.alpha], "lr": 5e-3, "weight_decay": 0.0},
    ])
    x = torch.randn(32, 32, generator=torch.Generator().manual_seed(42))
    target = torch.from_numpy(coords[:32]).float()
    valid = torch.ones(32, dtype=torch.bool)
    reconstructed, quant, _, _, full, prefix, _ = model(x, return_parts=True)
    target_phi = phi(target, head.sigma)
    aux = (head.alignment_loss(full, prefix, target_phi, valid)
           + CURV_WEIGHT * head.edge_curvature_loss())
    loss = reconstructed.square().mean() + quant + 0.02 * aux
    loss.backward()
    for parameter in head.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world
    opt.step()
    # Broadcast-compare every readout parameter and the curvature.
    head_drift = torch.zeros(())
    for parameter in head.head.parameters():
        ref = parameter.detach().clone()
        dist.broadcast(ref, 0)
        head_drift = torch.maximum(head_drift, (parameter.detach() - ref).abs().max())
    ref = head.alpha.detach().clone()
    dist.broadcast(ref, 0)
    curv_drift = (head.alpha.detach() - ref).abs().max()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite DDP geometry loss")
    dist.barrier()
    if rank == 0:
        print("HEAD_MOVED=%s" % (float((head.head.weight.detach() - initial).abs().sum()) > 0))
        print("DDP_OK world=%d loss=%.8f aux=%.8f head_diff=%.3g curv_diff=%.3g" %
              (world, float(loss.detach()), float(aux.detach()),
               float(head_drift), float(curv_drift)))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
