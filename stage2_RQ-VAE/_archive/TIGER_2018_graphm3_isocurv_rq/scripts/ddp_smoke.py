"""Four-rank gloo smoke for issue #524 (cold, calibration, warm, chart sync)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
from graphcoord import build_readout  # noqa: E402
from model import RQVAE  # noqa: E402
import train_rqvae as T  # noqa: E402


def _shard(rank: int, step: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(9000 + 31 * rank + step)
    return torch.randn(16, 32, generator=generator)


def _flat(values) -> torch.Tensor:
    return torch.cat([value.detach().reshape(-1) for value in values])


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(524)
    cfg = SimpleNamespace(hidden_sizes=(8,), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=32)
    head = build_readout(32, 32)
    model = DDP(raw, find_unused_parameters=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not n.endswith("chart.alpha")]
         + list(head.parameters()), "lr": 1e-3},
        {"params": [raw.chart.alpha], "lr": 5e-3, "weight_decay": 0.0},
    ])
    chart = raw.chart

    # Cold step: the chart is disabled and alpha must stay unused.
    batch = _shard(rank, 0)
    reconstructed, quant, _, _ = model(batch)
    loss = reconstructed.square().mean() + quant
    loss.backward()
    assert chart.alpha.grad is None
    T.sync_and_clip_external_grads(model, head, world, 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # Epoch-500 calibration and broadcast.
    if rank == 0:
        T.calibrate_chart(raw, _shard(0, 99), torch.randn(16, 32),
                          torch.ones(16, dtype=torch.bool))
    if world > 1:
        for buffer in chart.calibration_buffers().values():
            dist.broadcast(buffer, 0)
    chart.calibrated.fill_(True)
    chart.enabled = True

    # Warm steps on different shards.
    for step in (1, 2):
        batch = _shard(rank, step)
        (reconstructed, quant, _, _, charted, restored,
         encoded, curvature, gamma) = model(batch, return_quantized=True, return_chart=True)
        total = (reconstructed - batch).square().mean() + quant
        target = chart.forward_target(torch.randn(16, 32))
        total = total + T.chart_graph_loss(head, charted, target,
                                           torch.ones(16, dtype=torch.bool),
                                           weight=0.02, delta=1.0)
        total.backward()
        for name, parameter in chart.named_parameters():
            grad = parameter.grad
            if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
                raise RuntimeError(f"chart gradient invalid: {name}")
        T.sync_and_clip_external_grads(model, head, world, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if rank == 0:
        with T._rank0_rq_inference(raw):
            with torch.no_grad():
                raw(_shard(0, 9), return_quantized=True)
    dist.barrier()

    # Issue #527 periodic recalibration: rank-0 eval pass, then broadcast.
    if rank == 0:
        T.recalibrate_chart_latent(raw, 1.6 * _shard(0, 99))
    if world > 1:
        for buffer in chart.latent_buffers().values():
            dist.broadcast(buffer, 0)
    dist.barrier()
    batch = _shard(rank, 3)
    (reconstructed, quant, _, _, charted, restored,
     encoded, curvature, gamma) = model(batch, return_quantized=True, return_chart=True)
    total = (reconstructed - batch).square().mean() + quant
    total = total + T.chart_graph_loss(head, charted, chart.forward_target(torch.randn(16, 32)),
                                       torch.ones(16, dtype=torch.bool), weight=0.02, delta=1.0)
    total.backward()
    T.sync_and_clip_external_grads(model, head, world, 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    chart_flat = _flat(list(chart.parameters()) + list(chart.latent_buffers().values()))
    head_flat = _flat(head.parameters())
    diffs = []
    for flat in (chart_flat, head_flat):
        gathered = [torch.zeros_like(flat) for _ in range(world)]
        dist.all_gather(gathered, flat)
        stacked = torch.stack(gathered)
        diffs.append(float((stacked.max(0).values - stacked.min(0).values).abs().max()))
    if diffs[0] != 0.0 or diffs[1] != 0.0:
        raise RuntimeError(f"rank divergence chart={diffs[0]} head={diffs[1]}")
    if rank == 0:
        print("DDP_OK world=%d cold=%.8f chart_max_rank_diff=%.12f "
              "head_max_rank_diff=%.12f" % (world, float(loss.detach()), diffs[0], diffs[1]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
