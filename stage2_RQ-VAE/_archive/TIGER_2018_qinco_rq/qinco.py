"""Issue #354 group 10 (QINCo): prefix-modulated candidate codebooks.

candidate_{l,k} = base_{l,k} + P_l @ partial_{l-1}; the level residual is selected against
those candidates and the partial reconstruction is updated, so the same code index means a
different vector under a different prefix while the index range stays fixed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from model.layers import RQLayer, VQLayer


class QincoVQLayer(VQLayer):
    def __init__(self, codebook_size, codebook_dim, beta=0.25, sk_epsilon=-1.0, sk_iters=-1):
        super().__init__(codebook_size, codebook_dim, beta, sk_epsilon, sk_iters)
        self.partial_proj = torch.nn.Linear(codebook_dim, codebook_dim, bias=False)
        with torch.no_grad():
            self.partial_proj.weight.zero_()

    def candidates(self, partial: torch.Tensor) -> torch.Tensor:
        base = self.get_code_embs()                       # [K, d]
        if partial is None:
            return base
        delta = self.partial_proj(partial)                # [B, d]
        return base.unsqueeze(0) + delta.unsqueeze(1)     # [B, K, d]

    def forward_level(self, x: torch.Tensor, partial: torch.Tensor | None, infer_use_sk: bool):
        latent = x.view(-1, self.dim)
        cand = self.candidates(partial)
        if cand.dim() == 2:
            dist = (latent.pow(2).sum(1, keepdim=True) - 2 * latent @ cand.t()
                    + cand.pow(2).sum(1, keepdim=True).t())
        else:
            per_item = cand.shape[0]
            dist = (latent.pow(2).sum(1, keepdim=True).unsqueeze(1)
                    - 2 * (cand @ latent.unsqueeze(-1)).squeeze(-1)
                    + cand.pow(2).sum(-1))
            if per_item not in (1, latent.shape[0]):
                dist = dist.expand(latent.shape[0], -1, -1)
        idx = self._indices(dist, infer_use_sk)
        picked = cand[torch.arange(cand.shape[0], device=cand.device), idx] if cand.dim() == 3 else cand[idx]
        picked = picked.view(x.shape)
        quant_loss = F.mse_loss(picked, x.detach()) + self.beta * F.mse_loss(x, picked.detach())
        picked = x + (picked - x).detach()
        return picked, quant_loss, idx.view(*x.shape[:-1])


class QincoRQLayer(RQLayer):
    def __init__(self, config):
        super().__init__(config)
        self.vq_layers = torch.nn.ModuleList([
            QincoVQLayer(layer.n_embed, layer.dim, layer.beta,
                         layer.sk_epsilon if layer.use_sk else -1.0, layer.sk_iters if layer.use_sk else -1)
            for layer in self.vq_layers
        ])
    def forward(self, x, infer_use_sk: bool = False):
        partial = None
        residual = x
        quantized = torch.zeros_like(x)
        total = 0.0
        unused = 0.0
        out = torch.empty(x.shape[0], self.codebook_num, dtype=torch.long, device=x.device)
        for level, layer in enumerate(self.vq_layers):
            q, qloss, idx = layer.forward_level(residual, partial, infer_use_sk)
            residual = residual - q
            partial = q if partial is None else partial + q
            quantized = quantized + q
            total = total + qloss
            out[:, level] = idx
            unused += 0.0
        return quantized, total / self.codebook_num, 0.0, out
