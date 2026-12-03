"""Four-rank gloo smoke for issue #523 (cold + warm, different shards, field sync)."""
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
import ricci as RC  # noqa: E402
import train_rqvae as T  # noqa: E402


def _shard(rank: int, step: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7000 + 17 * rank + step)
    return torch.randn(16, 32, generator=generator)


def _field_flat(field) -> torch.Tensor:
    return torch.cat([value.detach().reshape(-1) for value in field.parameters()])


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(523)
    cfg = SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=32)
    head = RC.HierGyroLinear(32, 8)
    field = RC.HierCurvField()
    model = DDP(raw)
    optimizer = torch.optim.AdamW([
        {"params": list(model.parameters()) + list(head.parameters()), "lr": 1e-3},
        {"params": list(field.parameters()), "lr": 5e-3, "weight_decay": 0.0},
    ])

    def step(batch, cold: bool, weight: float):
        if cold:
            reconstructed, quant, _, _ = model(batch)
            loss, _ = raw.compute_loss(batch, reconstructed, quant)
            total = loss
        else:
            (reconstructed, quant, _, _, quantized, z12, q3,
             c12, c3) = model(batch, return_quantized=True, return_parts=True,
                              cold_curvature=False, field=field)
            loss, _ = raw.compute_loss(batch, reconstructed, quant)
            aux = RC.hier_graph_loss(head, z12, q3, torch.zeros(16, 8),
                                     torch.ones(16, dtype=torch.bool), c12, c3,
                                     cold_curvature=False, weight=weight, delta=1.0)
            anchor = RC.ricci_loss(field, quantized, torch.zeros(16),
                                   torch.ones(16, dtype=torch.bool), weight=weight)
            total = loss + aux + anchor
        total.backward()
        T.sync_and_clip_external_grads(model, head, field, world, 1.0)
        if not cold:
            for name, parameter in field.named_parameters():
                grad = parameter.grad
                if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                    raise RuntimeError(f"field gradient invalid: {name}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(total.detach())

    cold_loss = step(_shard(rank, 0), cold=True, weight=0.0)
    warm = [step(_shard(rank, 1), cold=False, weight=0.02),
            step(_shard(rank, 2), cold=False, weight=0.02)]
    if rank == 0:
        with T._rank0_rq_inference(raw):
            with torch.no_grad():
                raw(_shard(0, 9), return_quantized=True)
    dist.barrier()
    flat = _field_flat(field)
    gathered = [torch.zeros_like(flat) for _ in range(world)]
    dist.all_gather(gathered, flat)
    stacked = torch.stack(gathered)
    max_diff = float((stacked.max(dim=0).values - stacked.min(dim=0).values).abs().max())
    if max_diff != 0.0:
        raise RuntimeError(f"field diverged across ranks: {max_diff}")
    if rank == 0:
        print("DDP_OK world=%d cold=%.8f warm=%.8f,%.8f field_max_rank_diff=%.12f"
              % (world, cold_loss, warm[0], warm[1], max_diff))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
