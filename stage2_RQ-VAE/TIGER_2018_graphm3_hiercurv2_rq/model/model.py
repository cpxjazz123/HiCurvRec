"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, RQLayer
from gyrocurv import GyroLinear
from ricci import HierGyroLinear


class HierDecoder(nn.Module):
    """Decoder whose first 32->N layer is the hierarchical Gyro-Linear map."""

    def __init__(self, sizes, dropout: float):
        super().__init__()
        self.first = HierGyroLinear(sizes[0], sizes[1])
        self.rest = MLP(list(sizes[1:]), dropout)

    def forward(self, z12, q3, c12=None, c3=None, cold_curvature: bool = True):
        return self.rest(F.relu(self.first(z12, q3, c12, c3,
                                           cold_curvature=cold_curvature)))


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        self.rq = RQLayer(config)
        self.decoder = HierDecoder(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False,
                cold_curvature: bool = True, field=None, return_parts: bool = False):
        encoded = self.encoder(embeddings)
        if return_parts:
            quantized, quant_loss, unused_codes, tokens, parts = self.rq(
                encoded, return_parts=True)
            z12 = parts[0] + parts[1]
            q3 = parts[2]
            if cold_curvature or field is None:
                c12, c3 = None, None
            else:
                c12 = field.prefix_curvatures(quantized)
                c3 = field.level3_curvatures()
            reconstructed = self.decoder(z12, q3, c12, c3,
                                         cold_curvature=cold_curvature)
            base = (reconstructed, quant_loss, int(unused_codes), tokens)
            if return_quantized:
                # Issue #522: expose the cumulative STE tensor, the L1+L2
                # prefix, the L3 residual and the per-sample curvatures.
                return (*base, quantized, z12, q3, c12, c3)
            return (*base, z12, q3)
        quantized, quant_loss, unused_codes, tokens = self.rq(encoded)
        zero = torch.zeros_like(quantized)
        reconstructed = self.decoder(quantized, zero, None, None,
                                     cold_curvature=cold_curvature)
        base = (reconstructed, quant_loss, int(unused_codes), tokens)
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
