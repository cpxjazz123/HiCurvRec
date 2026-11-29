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

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        encoded = self.encoder(embeddings)
        quantized, quant_loss, unused_codes, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)
        return reconstructed, quant_loss, int(unused_codes), tokens

    def forward_chunks(
        self, embeddings: torch.Tensor, chunk_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:
        """The per-4096-chunk quantizer semantics in one batched encoder/decoder pass.

        The encoder and decoder see the whole concatenated pool (row-wise, identical
        to the per-chunk passes); the residual quantizer still walks every 4096-chunk
        separately, so the Sinkhorn row regime, the assignment floor counts, the
        codebook usage and the per-chunk losses are the serial accumulation's.
        Returns (reconstructed, loss, recon_loss, unused_codes, tokens).
        """
        encoded = self.encoder(embeddings)
        n = int(encoded.shape[0])
        chunk_size = max(1, int(chunk_size))
        quantized = torch.empty_like(encoded)
        tokens = torch.empty((n, self.rq.codebook_num), dtype=torch.long, device=encoded.device)
        quant_loss: torch.Tensor | float = 0.0
        unused_codes = 0
        for start in range(0, n, chunk_size):
            sl = slice(start, min(start + chunk_size, n))
            quant, quant_chunk_loss, unused, chunk_tokens = self.rq(encoded[sl])
            quantized[sl] = quant
            tokens[sl] = chunk_tokens
            quant_loss = quant_loss + quant_chunk_loss
            unused_codes += unused
        reconstructed = self.decoder(quantized)
        # the historical per-chunk mean: F.mse_loss over each 4096 chunk
        recon_loss = torch.zeros((), device=encoded.device)
        n_chunks = 0
        for start in range(0, n, chunk_size):
            sl = slice(start, min(start + chunk_size, n))
            recon_loss = recon_loss + F.mse_loss(reconstructed[sl], embeddings[sl])
            n_chunks += 1
        recon_loss = recon_loss / n_chunks
        total = recon_loss + quant_loss / n_chunks
        return reconstructed, total, recon_loss, int(unused_codes), tokens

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
