"""Volume-preserving conformal parallel transport for issue #597."""
from __future__ import annotations
import torch
import torch.distributed as dist

CMAX = 0.8
BLOCKS = 4
BLOCK_DIM = 8
DELTA = 8.0

def raw_to_curvature(raw_c: torch.Tensor) -> torch.Tensor:
    return CMAX * torch.tanh(raw_c)

def init_raw_curvature(curvatures) -> torch.Tensor:
    c = torch.as_tensor(curvatures, dtype=torch.float32)
    return torch.atanh(torch.clamp(c / CMAX, -0.99, 0.99))

def block_lambda(prefix: torch.Tensor, raw_c: torch.Tensor) -> torch.Tensor:
    if prefix.shape[-1] != BLOCKS * BLOCK_DIM:
        raise ValueError("prefix width must be 4 * 8")
    if raw_c.shape != (BLOCKS,):
        raise ValueError("raw curvature must have four blocks")
    blocks = prefix.detach().reshape(prefix.shape[0], BLOCKS, BLOCK_DIM)
    rho = blocks.square().sum(-1) / (blocks.square().sum(-1) + DELTA)
    c = raw_to_curvature(raw_c)
    return 1.0 / (1.0 + c.unsqueeze(0) * rho)

def normalized_lambda(lam: torch.Tensor, running_rms: torch.Tensor, training: bool) -> torch.Tensor:
    if training:
        mean_sq = lam.square().mean(0).detach()
        if dist.is_initialized():
            dist.all_reduce(mean_sq, op=dist.ReduceOp.SUM)
            mean_sq /= dist.get_world_size()
        rms = torch.sqrt(mean_sq + 1e-12)
        with torch.no_grad():
            running_rms.mul_(0.99).add_(rms, alpha=0.01)
    else:
        rms = running_rms
    return lam / rms.unsqueeze(0)
