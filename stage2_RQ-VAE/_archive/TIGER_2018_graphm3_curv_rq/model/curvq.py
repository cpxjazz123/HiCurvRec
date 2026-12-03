"""Issue #505: curvature-adaptive residual quantization on the kappa manifold.

Each quantization level owns a learnable curvature c_l (initial 0).  Codes are
selected by squared geodesic distance on M_{c_l}; the VQ loss uses the same
distance divided by the differentiable batch geometry scale rho(c_l; r) so that
positive curvature cannot cheat by shrinking all distances.  The residual
recursion happens on the manifold, while the straight-through path stays in the
origin tangent space.  At c_l = 0 every expression reduces to the frozen
Euclidean RQLayer component by component.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as distributed
import torch.nn.functional as F
import torch.nn as nn

from curvature import (CurvatureBank, add_c, exp0, geodesic_sq, log0,
                       pair_scale_ratio)
from .layers import VQLayer


class CurvVQLayer(VQLayer):
    """One residual level with its own learnable curvature."""

    def __init__(self, codebook_size: int, codebook_dim: int, beta: float,
                 sk_epsilon: float, sk_iters: int, bank: CurvatureBank, level: int):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters)
        self.bank = bank
        self.level = int(level)

    def curvature(self) -> torch.Tensor:
        return self.bank.c()[self.level]

    def _assign(self, latent: torch.Tensor, infer_use_sk: bool):
        c = self.curvature()
        p = exp0(latent, c)
        q = exp0(self.get_code_embs(), c)
        d2 = geodesic_sq(p, q, c)
        idx = self._indices(d2, infer_use_sk)
        return c, p, q, d2, idx

    def _counts(self, idx: torch.Tensor, infer_use_sk: bool) -> int:
        onehot = F.one_hot(idx, self.n_embed)
        used = onehot.sum(0)
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        return int((used == 0).sum().item())

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        latent = x.view(-1, self.dim)
        c, p, q, d2, idx = self._assign(latent, infer_use_sk)
        e = F.embedding(idx, self.get_code_embs())
        x_q = x + (e.view(x.shape) - x).detach()
        unused = self._counts(idx, infer_use_sk)

        rho = pair_scale_ratio(latent, c)
        self._last_rho = float(rho.detach())
        gather = idx.view(-1, 1)
        d2_code = geodesic_sq(p.detach(), q, c).gather(1, gather).squeeze(1)
        d2_data = geodesic_sq(p, q.detach(), c).gather(1, gather).squeeze(1)
        scale = rho * rho
        loss = d2_code.div(scale).mean() / self.dim + self.beta * d2_data.div(scale).mean() / self.dim
        return x_q, loss, unused, idx.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.get_code_embs())


class CurvRQLayer(nn.Module):
    """Residual stack with per-level curvatures and manifold recursion."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.codebook_num = int(config.codebook_num)
        self.codebook_dim = int(config.codebook_dim)
        if isinstance(config.codebook_size, int):
            sizes = [int(config.codebook_size)] * self.codebook_num
        else:
            sizes = [int(size) for size in config.codebook_size]
        self.codebook_sizes = sizes
        self.bank = CurvatureBank(self.codebook_num)
        self.vq_layers = nn.ModuleList([
            CurvVQLayer(size, self.codebook_dim, float(config.beta),
                        float(config.sk_epsilon) if level == self.codebook_num - 1 else -1.0,
                        int(config.sk_iters) if level == self.codebook_num - 1 else -1,
                        self.bank, level)
            for level, size in enumerate(sizes)
        ])

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        quantized = torch.zeros(x.shape[0], self.codebook_dim, device=x.device, dtype=x.dtype)
        total_loss: torch.Tensor | float = 0.0
        unused_total = 0.0
        output = torch.empty(x.shape[0], self.codebook_num, dtype=torch.long, device=x.device)
        residual = x
        for level, layer in enumerate(self.vq_layers):
            z_hat, loss, unused, idx = layer(residual, infer_use_sk)
            quantized = quantized + z_hat
            total_loss = total_loss + loss
            unused_total += unused
            output[:, level] = idx
            c = layer.curvature()
            with torch.no_grad():
                p = exp0(residual, c)
                q = exp0(layer.embed_code(idx), c)
                residual = log0(add_c(-q, p, c), c)
        return quantized, total_loss / self.codebook_num, unused_total, output

    def rho_values(self):
        return [getattr(layer, "_last_rho", None) for layer in self.vq_layers]

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        residual = x
        for layer in self.vq_layers:
            residual = layer.init_codebook(residual, device)
            c = layer.curvature()
            with torch.no_grad():
                idx = torch.argmin(geodesic_sq(exp0(residual, c),
                                               exp0(layer.get_code_embs(), c), c), dim=-1)
                p = exp0(residual, c)
                q = exp0(layer.embed_code(idx), c)
                residual = log0(add_c(-q, p, c), c)
        return residual
