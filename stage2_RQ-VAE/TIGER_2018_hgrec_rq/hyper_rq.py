"""Issue #354 group 4 (HG-Rec-style): hyperbolic residual quantisation in the Poincare ball model.

Codebook entries live in the tangent space at the origin; distances use the ball metric with a
fixed curvature; the quantised vector is the log-map of the selected centroid, so the Euclidean
residual stack keeps its shape and the index export is unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from model.layers import RQLayer, VQLayer

CURVATURE = 1.0
EPS = 1e-8


def _ball(x: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    norm = x.norm(dim=-1, keepdim=True)
    scale = torch.where(norm > EPS, (torch.tanh(math.sqrt(c) * norm).clamp(max=1.0 - 1e-6)) / (math.sqrt(c) * norm),
                        torch.ones_like(norm))
    return x * scale


def _log0(b: torch.Tensor, c: float = CURVATURE) -> torch.Tensor:
    norm = b.norm(dim=-1, keepdim=True).clamp(max=1.0 - 1e-6)
    scale = torch.where(norm > EPS, torch.atanh(math.sqrt(c) * norm) / (math.sqrt(c) * norm),
                        torch.ones_like(norm))
    return b * scale


class HyperbolicVQLayer(VQLayer):
    def _distances(self, latent: torch.Tensor) -> torch.Tensor:
        c = CURVATURE
        b_lat = _ball(latent)
        b_emb = _ball(self.get_code_embs()).t()
        diff2 = (b_lat.pow(2).sum(1, keepdim=True) - 2 * b_lat @ b_emb
                 + b_emb.pow(2).sum(0, keepdim=True))
        denom = ((1 - c * b_lat.pow(2).sum(1, keepdim=True).clamp(max=1 - 1e-6))
                 * (1 - c * b_emb.pow(2).sum(0, keepdim=True).clamp(max=1 - 1e-6))).clamp_min(1e-8)
        arg = (1 + 2 * c * diff2 / denom).clamp_min(1.0 + 1e-7)
        return (2.0 / c) * torch.acosh(arg)

    def forward(self, x: torch.Tensor, infer_use_sk: bool = False):
        latent = x.view(-1, self.dim)
        cost = self._distances(latent)
        embed_ind = self._indices(cost, infer_use_sk)
        onehot = F.one_hot(embed_ind, self.n_embed)
        used = onehot.sum(0)
        from torch import distributed  # local import mirrors the frozen layer
        if distributed.is_initialized() and infer_use_sk is False and not getattr(self, "_skip_ddp_reduce", False):
            distributed.all_reduce(used, op=distributed.ReduceOp.SUM)
        unused_codes = int((used == 0).sum().item())
        x_q = _log0(_ball(self.get_code_embs()))[embed_ind].view(x.shape)
        quant_loss = F.mse_loss(x_q, x.detach()) + self.beta * F.mse_loss(x, x_q.detach())
        x_q = x + (x_q - x).detach()
        return x_q, quant_loss, unused_codes, embed_ind.view(*x.shape[:-1])

    def embed_code(self, embed_id: torch.Tensor) -> torch.Tensor:
        codes = _log0(_ball(self.get_code_embs()))
        return F.embedding(embed_id, codes)


class HyperbolicRQLayer(RQLayer):
    def __init__(self, config):
        super().__init__(config)
        layers = list(self.vq_layers)
        self.vq_layers = torch.nn.ModuleList([
            HyperbolicVQLayer(layer.n_embed, layer.dim, layer.beta, layer.sk_epsilon if layer.use_sk else -1.0,
                              layer.sk_iters if layer.use_sk else -1)
            for layer in layers
        ])
        for new, old in zip(self.vq_layers, layers):
            new.embed.weight.data.copy_(old.embed.weight.data)
