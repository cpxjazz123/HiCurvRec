"""Four-rank gloo smoke for issue #509: cold ramp and product-geometry gradient."""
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
from graphcoord import build_readout  # noqa: E402
import productcurv as PC  # noqa: E402


def main():
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(42)
    cfg = SimpleNamespace(hidden_sizes=(8, 16), codebook_num=3, codebook_size=(8, 8, 8),
                          codebook_dim=8, dropout=0.0, beta=0.25, vq_type="vq",
                          ema_decay=0.99, fix_code_embs=False, sk_epsilon=0.003, sk_iters=50)
    raw = RQVAE(cfg, in_dim=8)
    head = build_readout(8, 32)
    prod = PC.ProductCurv()
    for parameter in list(head.parameters()) + list(prod.parameters()):
        dist.broadcast(parameter.data, 0)
    model = DDP(raw)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters())
                            + list(prod.parameters()), lr=1e-3)
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(32, 8, generator=generator)
    target = torch.randn(32, 32, generator=torch.Generator().manual_seed(7))
    valid = torch.ones(32, dtype=torch.bool)

    reconstructed, quant, _, _ = model(x)
    cold = reconstructed.square().mean() + quant
    opt.zero_grad()
    cold.backward()
    cold_grads = [parameter.grad for parameter in prod.parameters()]
    opt.step()
    if any(grad is not None and float(grad.abs().sum()) != 0.0 for grad in cold_grads):
        raise RuntimeError("product geometry received a cold-ramp gradient")

    reconstructed, quant, _, _, quantized = model(x, return_quantized=True)
    graph, parts = PC.product_graph_loss(head, prod, quantized, target, valid,
                                         weight=0.02, return_parts=True)
    loss = reconstructed.square().mean() + quant + graph
    opt.zero_grad()
    loss.backward()
    for parameter in list(head.parameters()) + list(prod.parameters()):
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad /= world
    for name in ("alpha_h", "alpha_s", "gamma"):
        grad = getattr(prod, name).grad
        if grad is None or not bool(torch.isfinite(grad).all()):
            raise RuntimeError(f"{name} received no finite gradient")
        if float(grad.abs().sum()) == 0.0:
            raise RuntimeError(f"{name} gradient is zero under a non-zero target")
    opt.step()
    dist.barrier()

    local = torch.cat([p.detach().reshape(-1) for p in prod.parameters()])
    gathered = [torch.zeros_like(local) for _ in range(world)]
    dist.all_gather(gathered, local)
    for other in gathered[1:]:
        if not torch.allclose(other, gathered[0], atol=0.0):
            raise RuntimeError("product geometry diverged across ranks")
    if rank == 0:
        print("DDP_OK world=%d loss=%.8f coord=%.8f rel=%.8f gate=%s c=[%.6f,%.6f] "
              "alpha_h=%.6g alpha_s=%.6g gamma=%.6g" % (
                  world, float(loss.detach()), parts["coord"], parts["rel"],
                  [round(float(v), 6) for v in prod.gate().detach().cpu()],
                  float(prod.c_minus().detach().cpu()), float(prod.c_plus().detach().cpu()),
                  float(prod.alpha_h.grad.abs().sum()),
                  float(prod.alpha_s.grad.abs().sum()),
                  float(prod.gamma.grad.abs().sum())))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
