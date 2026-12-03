"""Four-rank gloo smoke for the issue #537 curvature encoder tail."""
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
import gyroenc as GY  # noqa: E402


def main() -> None:
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(16, 32), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=32, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=64)
    for module in raw.modules():
        if isinstance(module, (torch.nn.Linear, GY.GyroLinear)):
            torch.nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    head = build_readout(32, 32)
    torch.nn.init.xavier_normal_(head.weight)
    torch.nn.init.zeros_(head.bias)
    bank = GY.CurvBank()
    with torch.no_grad():
        raw.encoder.tail.weight.add_(rank * 1e-4)
        bank.alpha.add_(rank * 0.01)
    model = DDP(raw)
    for parameter in list(head.parameters()) + list(bank.parameters()):
        dist.broadcast(parameter.data, 0)
    opt = torch.optim.AdamW([
        {"params": list(model.parameters()) + list(head.parameters()),
         "lr": 1e-3, "weight_decay": 1e-4},
        {"params": list(bank.parameters()), "lr": 5e-3, "weight_decay": 0.0},
    ])
    x = torch.randn(64, 64, generator=torch.Generator().manual_seed(42))
    target = torch.randn(64, 32)
    valid = torch.ones(64, dtype=torch.bool)
    initial = raw.encoder.tail.weight.detach().clone()
    initial_alpha = bank.alpha.detach().clone()
    features = raw.encoder.forward_features(x)
    with torch.no_grad():
        raw.encoder.tail.calibrate_tau(features)
    dist.broadcast(raw.encoder.tail.tau, 0)
    reconstructed, quant, _, _, quantized = model(
        x, curvatures=bank.curvatures(), cold_curvature=False, return_quantized=True)
    loss = (reconstructed.square().mean() + quant
            + 0.02 * graph_coordinate_loss(head, quantized, target, valid))
    loss.backward()
    for parameter in list(head.parameters()) + list(bank.parameters()):
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world
    opt.step()
    drifts = {}
    for name, value in (("head", None), ("curv", bank.alpha.detach()),
                        ("tau", raw.encoder.tail.tau.detach())):
        if name == "head":
            drift = torch.zeros(())
            for parameter in head.parameters():
                ref = parameter.detach().clone()
                dist.broadcast(ref, 0)
                drift = torch.maximum(drift, (parameter.detach() - ref).abs().max())
        else:
            ref = value.clone()
            dist.broadcast(ref, 0)
            drift = (value - ref).abs().max()
        dist.all_reduce(drift, op=dist.ReduceOp.MAX)
        drifts[name] = float(drift)
    assert bool(torch.isfinite(loss))
    dist.barrier()
    if rank == 0:
        print("ENC_MOVED=%s" % (float((raw.encoder.tail.weight.detach() - initial).abs().sum()) > 0))
        print("CURV_MOVED=%s" % (float((bank.alpha.detach() - initial_alpha).abs().sum()) > 0))
        print("DDP_OK world=%d loss=%.8f head_diff=%.3g curv_diff=%.3g tau_diff=%.3g" %
              (world, float(loss.detach()), drifts["head"], drifts["curv"], drifts["tau"]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
