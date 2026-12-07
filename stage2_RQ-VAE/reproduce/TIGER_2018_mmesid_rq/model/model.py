"""Dual-branch MM-RQ-VAE used by MME-SID (arXiv:2509.02017v1).

The semantic branch is the frozen TIGER RQ-VAE path.  The auxiliary branch is
the same RQ-VAE applied to the frozen 64-d collaborative feature; it exists
only for the paper's cross-modal InfoNCE term and is never used to export SIDs.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .layers import MLP, RQLayer


class RQVAE(nn.Module):
    """Semantic + collaborative residual quantisation with shared recipe."""

    def __init__(self, config: Any, *, in_dim: int, collab_dim: int = 64):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        codebook_dim = int(config.codebook_dim)

        self.encoder_sizes = (int(in_dim), *hidden_sizes, codebook_dim)
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        self.rq = RQLayer(config)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

        self.collab_encoder_sizes = (int(collab_dim), *hidden_sizes, codebook_dim)
        self.collab_encoder = MLP(list(self.collab_encoder_sizes),
                                  dropout=float(config.dropout))
        self.collab_rq = RQLayer(config)
        self.collab_decoder = MLP(list(self.collab_encoder_sizes[::-1]),
                                  dropout=float(config.dropout))

    def forward(
        self,
        embeddings: torch.Tensor,
        collab: torch.Tensor,
        return_latent: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Return both reconstructions, both quantisation losses and SID tokens.

        The first three values preserve the baseline's public shape for callers
        that only need the semantic branch: ``(reconstructed, quant_loss,
        unused_codes)`` are followed by the semantic tokens.  The extra values
        are the collaborative branch and the two cumulative quantised vectors
        used by InfoNCE.
        """
        encoded = self.encoder(embeddings)
        quantized, quant_loss, unused_codes, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)

        collab_encoded = self.collab_encoder(collab)
        collab_quantized, collab_quant_loss, collab_unused, _ = self.collab_rq(collab_encoded)
        collab_reconstructed = self.collab_decoder(collab_quantized)

        result = (
            reconstructed,
            quant_loss,
            int(unused_codes),
            tokens,
            collab_reconstructed,
            collab_quant_loss,
            int(collab_unused),
            encoded,
            collab_encoded,
            quantized,
            collab_quantized,
        )
        return result

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False) -> torch.Tensor:
        """Semantic SIDs only; the auxiliary branch is not exported."""
        encoded = self.encoder(embeddings)
        _, _, _, tokens = self.rq(encoded, infer_use_sk=infer_use_sk)
        return tokens

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor, collab: torch.Tensor,
                      device: torch.device) -> None:
        encoded = self.encoder(embeddings)
        self.rq.init_codebook(encoded, device)
        collab_encoded = self.collab_encoder(collab)
        self.collab_rq.init_codebook(collab_encoded, device)
