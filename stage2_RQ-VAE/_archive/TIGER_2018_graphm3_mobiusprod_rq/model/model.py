"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP
from .mobius import MobiusRQLayer


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        self.rq = MobiusRQLayer(config)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False,
                curvatures: torch.Tensor | None = None):
        encoded = self.encoder(embeddings)
        quantized, quant_loss, unused_codes, tokens = self.rq(encoded, curvatures=curvatures)
        reconstructed = self.decoder(quantized)
        base = (reconstructed, quant_loss, int(unused_codes), tokens)
        if return_quantized:
            # Issue #378: the public cumulative hard-quantized tensor, including
            # the frozen STE.  The default four-tuple is unchanged for every
            # existing caller.
            return (*base, quantized)
        return base

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False,
                    curvatures: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.encoder(embeddings)
        _, _, _, tokens = self.rq(encoded, curvatures=curvatures, infer_use_sk=infer_use_sk)
        return tokens

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor,
                      curvatures: torch.Tensor | None = None) -> None:
        encoded = self.encoder(embeddings)
        self.rq.init_codebook(encoded, embeddings.device, curvatures=curvatures)

    def compute_loss(
        self,
        embeddings: torch.Tensor,
        reconstructed: torch.Tensor,
        quant_loss: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        recon_loss = F.mse_loss(reconstructed, embeddings)
        return recon_loss + quant_loss, recon_loss

    @torch.no_grad()
    def geometry_stats(self, embeddings: torch.Tensor,
                       curvatures: torch.Tensor | None = None) -> dict:
        encoded = self.encoder(embeddings)
        return self.rq.geometry_stats(encoded, curvatures)
