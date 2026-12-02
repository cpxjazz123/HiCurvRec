"""Four-rank gloo smoke for the issue #534 Gyro-Linear readout."""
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
import gyroclean as GY  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=32)
    head = GY.GyroLinear(32, 32)
    torch.nn.init.xavier_normal_(head.weight)
    torch.nn.init.zeros_(head.bias)
    bank = GY.CurvBank()
    # rank-dependent start to exercise the broadcast
    with torch.no_grad():
        head.weight.add_(rank * 1e-4)
        bank.alpha.add_(rank * 0.01)
    for parameter in list(head.parameters()) + list(bank.parameters()):
        dist.broadcast(parameter.data, 0)
    dist.broadcast(head.tau, 0)
    initial = head.weight.detach().clone()
    initial_alpha = bank.alpha.detach().clone()
    model = DDP(raw)
    opt = torch.optim.AdamW([
        {"params": list(model.parameters()) + list(head.parameters()),
         "lr": 1e-3, "weight_decay": 1e-4},
        {"params": list(bank.parameters()), "lr": 5e-3, "weight_decay": 0.0},
    ])
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(42))
    target = torch.randn(64, 32)
    valid = torch.ones(64, dtype=torch.bool)
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    with torch.no_grad():
        head.calibrate_tau(quantized)
    loss = reconstructed.square().mean() + quant + 0.02 * GY.gyro_graph_loss(
        head, quantized, target, valid, bank.curvatures(), cold_curvature=False)
    loss.backward()
    for parameter in list(head.parameters()) + list(bank.parameters()):
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world
    opt.step()
    head_drift = torch.zeros(())
    for parameter in head.parameters():
        ref = parameter.detach().clone()
        dist.broadcast(ref, 0)
        head_drift = torch.maximum(head_drift, (parameter.detach() - ref).abs().max())
    ref = bank.alpha.detach().clone()
    dist.broadcast(ref, 0)
    curv_drift = (bank.alpha.detach() - ref).abs().max()
    ref = head.tau.detach().clone()
    dist.broadcast(ref, 0)
    tau_drift = (head.tau.detach() - ref).abs().max()
    assert bool(torch.isfinite(loss))
    dist.barrier()
    if rank == 0:
        print("HEAD_MOVED=%s" % (float((head.weight.detach() - initial).abs().sum()) > 0))
        print("CURV_MOVED=%s" % (float((bank.alpha.detach() - initial_alpha).abs().sum()) > 0))
        print("DDP_OK world=%d loss=%.8f head_diff=%.3g curv_diff=%.3g tau_diff=%.3g" %
              (world, float(loss.detach()), float(head_drift), float(curv_drift),
               float(tau_drift)))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
