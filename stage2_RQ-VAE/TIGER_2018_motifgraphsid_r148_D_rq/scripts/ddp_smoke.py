#!/usr/bin/env python3
"""Gloo distributed smoke for the MotifGraphSID cumulative-readout objective."""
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
from losses import build_loss  # noqa: E402
from motifgraphsid import build_readout, structure_distillation_loss  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(
        hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
        codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
        ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1,
    )
    raw = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 8)
    model = DDP(raw)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    generator = torch.Generator().manual_seed(42 + rank)
    batch = torch.randn(16, 8, generator=generator)
    reconstructed, quant_parts, _, _, quantized = model(batch, return_quantized=True)
    rq_loss, _ = build_loss(cfg)(reconstructed, batch, quant_parts)
    target = torch.randn(16, 8, generator=torch.Generator().manual_seed(99))
    valid = torch.ones(16, dtype=torch.bool)
    aux = structure_distillation_loss(head, quantized, target, valid, weight=0.05)
    total = rq_loss + aux
    if not bool(torch.isfinite(total)):
        raise RuntimeError("non-finite DDP loss")
    total.backward()
    for parameter in head.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= float(world)
    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
    optimizer.step()
    dist.barrier()
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f aux=%.8f" %
              (world, float(total.detach()), float(aux.detach())), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
