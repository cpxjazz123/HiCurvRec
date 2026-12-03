"""Issue #507: curvature-adaptive residual quantization with the four fixes.

1. ``init_codebook`` subtracts the selected code exactly once (parent returns an
   already-subtracted residual; the fixed version keeps the pre-quantization
   residual and computes one manifold subtraction).
2. The VQ loss keeps the full ``d exp_0^c / dc`` gradient: only the tangent
   inputs and the codebook parameters are detached, never ``exp0(..., c)``.
3. The global pair ratio is replaced by the per-sample isotropic Jacobi factor
   ``s_iso^2(||r||; c)`` which cancels the local VQ contraction 1:1.
4. Every norm is ``safe_norm`` (finite gradient at coincident points).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as distributed
import torch.nn.functional as F
import torch.nn as nn

from curvature import (CurvatureBank, add_c, dist_c, exp0, geodesic_sq, log0,
                       s_iso_sq, safe_norm)
from model.layers import VQLayer


class CurvVQLayer(VQLayer):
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
        c, p, q_all, d2, idx = self._assign(latent, infer_use_sk)
        e = F.embedding(idx, self.get_code_embs())
        x_q = x + (e.view(x.shape) - x).detach()
        unused = self._counts(idx, infer_use_sk)

        # Full curvature gradient: detach only the tangent inputs / codebook.
        p_sg = exp0(latent.detach(), c)
        q_sel = exp0(e, c)
        q_sel_sg = exp0(e.detach(), c)
        d2_code = dist_c(p_sg, q_sel, c).pow(2)
        d2_data = dist_c(p, q_sel_sg, c).pow(2)

        radius = safe_norm(latent.detach())
        scale = s_iso_sq(radius, c, self.dim)
        self._last_s_iso = float(scale.mean().detach())
        loss = (d2_code / scale).mean() / self.dim + self.beta * (d2_data / scale).mean() / self.dim
        return x_q, loss, unused, idx.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        return F.embedding(embed_id, self.get_code_embs())


class CurvRQLayer(nn.Module):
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

    def s_iso_values(self):
        return [getattr(layer, "_last_s_iso", None) for layer in self.vq_layers]

    def init_codebook(self, x: torch.Tensor, device: torch.device) -> torch.Tensor:
        residual = x
        for layer in self.vq_layers:
            prev = residual
            layer.init_codebook(prev, device)  # sets the KMeans centers only
            c = layer.curvature()
            with torch.no_grad():
                p = exp0(prev, c)
                q_all = exp0(layer.get_code_embs(), c)
                idx = torch.argmin(geodesic_sq(p, q_all, c), dim=-1)
                q = exp0(layer.embed_code(idx), c)
                residual = log0(add_c(-q, p, c), c)
        return residual
