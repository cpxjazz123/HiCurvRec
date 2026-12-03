"""Four-rank gloo smoke for issue #511: cold curvature, warm geometry gradient."""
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
import mobiusq as MQ  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=-1.0, sk_iters=-1)
    raw = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 32)
    bank = MQ.CurvBank()
    for parameter in list(head.parameters()) + list(bank.parameters()):
        dist.broadcast(parameter.data, 0)
    model = DDP(raw)
    opt = torch.optim.AdamW([
        {"params": list(model.parameters()) + list(head.parameters()), "lr": 1e-3},
        {"params": list(bank.parameters()), "lr": 3e-3},
    ])
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(32, 8, generator=generator)
    target = torch.randn(32, 32, generator=torch.Generator().manual_seed(7))
    valid = torch.ones(32, dtype=torch.bool)

    cold_curv = bank.zero()
    reconstructed, quant, _, _ = model(x, curvatures=cold_curv)
    cold = reconstructed.square().mean() + quant
    opt.zero_grad()
    cold.backward()
    if bank.alpha.grad is not None and float(bank.alpha.grad.abs().sum()) != 0.0:
        raise RuntimeError("cold curvature received a gradient")
    opt.step()

    warm_curv = bank.curvatures()
    reconstructed, quant, _, _, quantized = model(x, return_quantized=True, curvatures=warm_curv)
    graph = graph_coordinate_loss(head, quantized, target, valid, weight=0.02)
    loss = reconstructed.square().mean() + quant + graph
    opt.zero_grad()
    loss.backward()
    for parameter in list(head.parameters()) + list(bank.parameters()):
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world
    grad = bank.alpha.grad
    if grad is None or not bool(torch.isfinite(grad).all()):
        raise RuntimeError("curvature received no finite gradient")
    if float(grad.abs().sum()) == 0.0:
        raise RuntimeError("curvature gradient is zero at alpha=0")
    torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters())
                                   + list(bank.parameters()), 1.0)
    opt.step()
    dist.barrier()

    local = torch.cat([p.detach().reshape(-1) for p in bank.parameters()])
    gathered = [torch.zeros_like(local) for _ in range(world)]
    dist.all_gather(gathered, local)
    for other in gathered[1:]:
        if not torch.allclose(other, gathered[0], atol=0.0):
            raise RuntimeError("curvature parameters diverged across ranks")
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f graph=%.8f quant=%.8f c=%s "
              "alpha_grad=%.6g head_grad=%.6g" % (
                  world, float(loss.detach()), float(graph.detach()), float(quant.detach()),
                  [round(float(v), 6) for v in bank.curvatures().detach().cpu()],
                  float(bank.alpha.grad.abs().sum()),
                  float(head.weight.grad.abs().sum())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
