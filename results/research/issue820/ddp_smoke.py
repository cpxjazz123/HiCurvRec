"""Real world_size=4 DDP smoke for the #820 directed graphffl v18 curvature path (gloo)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = next(p for p in Path(__file__).resolve().parents
            if (p / "tools/research/stage2/contract.py").is_file())
TREE = ROOT / "stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq"
sys.path.insert(0, str(TREE))
import curvdiff_ffl as CD  # noqa: E402
import geokernel_v18_ffl as K  # noqa: E402


def main() -> None:
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        gen = torch.Generator().manual_seed(42 + rank)
        yu = torch.randn(16, 32, dtype=torch.float64, generator=gen) * .3
        yv = torch.randn(16, 32, dtype=torch.float64, generator=gen) * .3
        scales = torch.ones(4, dtype=torch.float64)
        cal = K.load_calibration()
        curvatures = torch.tensor(cal["curvatures"], dtype=torch.float64, requires_grad=True)
        loss = CD.manifold_distance(yu, yv, curvatures, scales).sum()
        loss.backward()
        grad = curvatures.grad.detach().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        grad = grad / world
        if rank == 0:
            local = curvatures.grad.detach()
            print(json.dumps({
                "world_size": world,
                "loss": float(loss.detach()),
                "grad": [float(x) for x in grad],
                "finite": bool(torch.isfinite(grad).all()),
                "nonzero": float(grad.abs().sum()) > 0.0,
                "kernel_min": float(K.kernel_value(
                    torch.randn(8, 4, dtype=torch.float64).abs().numpy(), [1., 1., 1., 1.],
                    cal["curvatures"], cal["gain"]).min()),
                "rank0_grad": [float(x) for x in local],
            }, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
