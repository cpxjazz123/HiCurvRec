"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import MLP, RQLayer
from curvchart import CurvChart


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        self.rq = RQLayer(config)
        self.chart = CurvChart()
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

    def _isocurv_quantize(self, encoded: torch.Tensor, *, infer_use_sk: bool = False):
        """Prefix-curved L1/L2, exact Euclidean pullback for the L3 residual."""
        charted = self.chart.forward_latent(encoded)
        vq1, vq2, vq3 = self.rq.vq_layers
        q1, loss1, unused1, idx1 = vq1(charted, infer_use_sk)
        q2, loss2, unused2, idx2 = vq2(charted - q1, infer_use_sk)
        prefix = q1 + q2
        curvature = self.chart.curvatures()
        identity = (not self.chart.enabled) or bool((curvature == 0).all())
        if identity:
            # Bitwise match with the Euclidean RQLayer accumulation order.
            restored12 = prefix
            residual3 = (encoded - q1) - q2
        else:
            restored12 = self.chart.inverse_latent(prefix)
            residual3 = encoded - restored12
        q3, loss3, unused3, idx3 = vq3(residual3, infer_use_sk)
        h_hat = restored12 + q3
        quant_loss = (loss1 + loss2 + loss3) / 3.0
        tokens = torch.stack([idx1, idx2, idx3], dim=-1)
        return h_hat, quant_loss, int(unused1 + unused2 + unused3), tokens, prefix

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False,
                return_chart: bool = False):
        encoded = self.encoder(embeddings)
        h_hat, quant_loss, unused_codes, tokens, prefix = self._isocurv_quantize(encoded)
        reconstructed = self.decoder(h_hat)
        charted_full = self.chart.forward_latent(h_hat)
        base = (reconstructed, quant_loss, int(unused_codes), tokens)
        if return_chart:
            # Issue #527: chart-space full latent (readout), Euclidean restored
            # latent, encoder output and the curvature/gamma of the step.
            curvature = self.chart.curvatures()
            gamma = (self.chart.gamma_latent(curvature) if self.chart.enabled
                     else torch.ones_like(curvature))
            return (*base, charted_full, h_hat, encoded, curvature, gamma)
        if return_quantized:
            # Public cumulative hard-quantized latent (Euclidean h_hat).
            return (*base, h_hat)
        return base

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False) -> torch.Tensor:
        encoded = self.encoder(embeddings)
        _, _, _, tokens, _ = self._isocurv_quantize(encoded, infer_use_sk=infer_use_sk)
        return tokens

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor) -> None:
        if self.chart.enabled:
            raise RuntimeError("codebooks must be initialized before enabling the chart")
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
