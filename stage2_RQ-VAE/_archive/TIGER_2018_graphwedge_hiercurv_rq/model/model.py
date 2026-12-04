"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, RQLayer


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

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False,
                return_prefixes: bool = False):
        encoded = self.encoder(embeddings)
        rq_output = self.rq(encoded, return_prefixes=return_prefixes)
        if return_prefixes:
            quantized, quant_loss, unused_codes, tokens, prefixes = rq_output
        else:
            quantized, quant_loss, unused_codes, tokens = rq_output
        reconstructed = self.decoder(quantized)
        base = (reconstructed, quant_loss, int(unused_codes), tokens)
        if return_prefixes:
            # Issue #560: s1/s2/s3 cumulative prefixes; s3 is the public vector.
            return (*base, quantized, prefixes)
        if return_quantized:
            # Issue #378: the public cumulative hard-quantized tensor, including
            # the frozen STE.  The default four-tuple is unchanged for every
            # existing caller.
            return (*base, quantized)
        return base

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False) -> torch.Tensor:
        encoded = self.encoder(embeddings)
        _, _, _, tokens = self.rq(encoded, infer_use_sk=infer_use_sk)
        return tokens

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
