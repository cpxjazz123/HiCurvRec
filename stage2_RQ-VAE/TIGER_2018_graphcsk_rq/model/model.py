"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, RQLayer
from .curvature import load_features


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        self.rq = RQLayer(config)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))
        self.register_buffer("curvature_features", load_features())

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False):
        encoded = self.encoder(embeddings)
        quantized, quant_loss, unused_codes, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)
        base = (reconstructed, quant_loss, int(unused_codes), tokens)
        if return_quantized:
            # Issue #378: the public cumulative hard-quantized tensor, including
            # the frozen STE.  The default four-tuple is unchanged for every
            # existing caller.
            return (*base, quantized)
        return base

    @staticmethod
    def _curvature_sinkhorn(centered, epsilon_rows, iterations):
        logq = -centered / epsilon_rows[:, None]
        b, k = logq.shape
        logq = logq - torch.logsumexp(logq, dim=(0, 1), keepdim=True)
        for _ in range(iterations):
            logq = logq - torch.logsumexp(logq, dim=0, keepdim=True) - torch.log(torch.tensor(float(k), dtype=logq.dtype, device=logq.device))
            logq = logq - torch.logsumexp(logq, dim=1, keepdim=True) - torch.log(torch.tensor(float(b), dtype=logq.dtype, device=logq.device))
        return logq

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False,
                    item_ids: torch.Tensor | None = None) -> torch.Tensor:
        if item_ids is None:
            item_ids = torch.arange(embeddings.shape[0], device=embeddings.device)
        encoded = self.encoder(embeddings)
        residual = encoded
        output = torch.empty((encoded.shape[0], self.rq.codebook_num), dtype=torch.long, device=encoded.device)
        for level, layer in enumerate(self.rq.vq_layers):
            distances = layer._distances(residual)
            if level == self.rq.codebook_num - 1:
                centered = layer.center_distance(distances).double()
                curvature = self.curvature_features.to(device=encoded.device, dtype=torch.float64)[item_ids, 0]
                epsilon = float(layer.sk_epsilon) * torch.exp(torch.tanh(curvature))
                idx = self._curvature_sinkhorn(centered, epsilon, int(layer.sk_iters)).argmax(dim=-1)
            else:
                idx = distances.argmin(dim=-1)
            output[:, level] = idx
            residual = residual - layer.embed_code(idx)
        return output

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor) -> None:
        encoded = self.encoder(embeddings)
        self.rq.init_codebook(encoded, embeddings.device)

    def compute_loss(
        self,
        embeddings: torch.Tensor,
        reconstructed: torch.Tensor,
        quant_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        recon_loss = F.mse_loss(reconstructed, embeddings)
        return recon_loss + quant_loss, recon_loss
