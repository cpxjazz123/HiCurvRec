"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from losses import build_loss, reconstruction_loss

from .layers import MLP, RQLayer


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int, distance=None):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        # The metric comes from the caller; the model does not choose one.
        self.rq = RQLayer(config, distance=distance)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

    def forward(
        self,
        embeddings: torch.Tensor,
        return_quantized: bool = False,
        return_levels: bool = False,
    ):
        """Return the reconstruction, the per-level loss parts, unused codes, tokens.

        The parts are `(commitment, codebook)` pairs, one per residual level; the
        model does not turn them into a scalar. That is `losses/quantization.py`.
        ``return_quantized=True`` appends the public cumulative hard-quantized
        tensor (the existing STE path) while keeping the default four-tuple intact;
        ``return_levels=True`` additionally/alternatively exposes the per-level
        hard-quantized tensors without changing defaults.
        """
        encoded = self.encoder(embeddings)
        if return_levels:
            quantized, quant_parts, unused_codes, tokens, level_quantized = self.rq(
                encoded, return_quantized_levels=True
            )
        else:
            quantized, quant_parts, unused_codes, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)
        base = (reconstructed, quant_parts, int(unused_codes), tokens)
        if return_quantized and return_levels:
            return (*base, quantized, level_quantized)
        if return_quantized:
            return (*base, quantized)
        if return_levels:
            return (*base, level_quantized)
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
        quant,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Total and reconstruction loss, computed by the registry, not here.

        `quant` is what `forward` handed out: the per-level `(commitment, codebook)`
        parts. A caller outside the trainer that computed the scalar itself may still
        pass that scalar, which is added as before -- the framework's checkpoint probe
        does exactly that with a tree whose forward returns a loss.
        """
        if torch.is_tensor(quant):
            recon_only = reconstruction_loss(reconstructed, embeddings)
            return recon_only + quant, recon_only
        total, components = build_loss(self.config)(reconstructed, embeddings, quant)
        return total, components["reconstruction"]
