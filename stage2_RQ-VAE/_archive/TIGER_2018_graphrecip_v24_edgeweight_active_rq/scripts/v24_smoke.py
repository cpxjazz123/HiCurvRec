"""Issue #1058: v24 edge-kernel DDP / CUDA smoke (no training, no data)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
import v24_edgeweight as EW  # noqa: E402


def _loss(device: torch.device):
    ci = torch.tensor([-1.0, 0.5, 2.0, -0.25], dtype=torch.float64, device=device,
                      requires_grad=True)
    cj = torch.tensor([0.25, -0.75, 1.5, 0.75], dtype=torch.float64, device=device,
                      requires_grad=True)
    gain = torch.tensor(0.8, dtype=torch.float64, device=device, requires_grad=True)
    value = EW.kernel_torch(ci, cj, gain)
    return value.sum(), (ci, cj, gain)


def main() -> int:
    if "--ddp" in sys.argv:
        import torch.distributed as dist
        dist.init_process_group(backend="gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        loss, tensors = _loss(torch.device("cpu"))
        loss.backward()
        for tensor in tensors:
            dist.all_reduce(tensor.grad, op=dist.ReduceOp.SUM)
            tensor.grad /= world
            if not bool(torch.isfinite(tensor.grad).all()) or float(tensor.grad.abs().sum()) == 0.0:
                raise RuntimeError("non-finite or zero v24 kernel gradient")
        dist.barrier()
        if rank == 0:
            print(f"V24_DDP_OK world={world} loss={float(loss.detach()):.8f}")
        dist.destroy_process_group()
        return 0

    if not torch.cuda.is_available():
        print("V24_CUDA_SKIP cuda unavailable", file=sys.stderr)
        return 2
    device = torch.device("cuda:0")
    loss, tensors = _loss(device)
    loss.backward()
    if not bool(torch.isfinite(loss)) or any(
            t.grad is None or float(t.grad.abs().sum()) == 0.0 for t in tensors):
        raise RuntimeError("non-finite or zero v24 kernel gradient on CUDA")
    torch.cuda.synchronize()
    print(f"V24_CUDA_OK device={torch.cuda.get_device_name(0)} loss={float(loss.detach()):.8f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
