"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec (CARD NU-RQ-VAE)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F

from losses import build_loss, reconstruction_loss

from .layers import MLP, RQLayer
from card import NonUniformTransform


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int, distance=None):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        # CARD (author nu_rqvae.py): the learnable transform sits between the
        # encoder and the residual quantiser; the decoder receives T^{-1}(q).
        self.nvq = NonUniformTransform(int(config.codebook_dim))
        # The metric comes from the caller; the model does not choose one.
        self.rq = RQLayer(config, distance=distance)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

    def forward(self, embeddings: torch.Tensor, return_nuq: bool = False):
        """Return reconstruction, per-level loss parts, unused codes, tokens.

        ``return_nuq=True`` also returns ``||T^{-1}(T(z)) - z||^2`` on the real
        forward path; the flag rides through DDP's forward so gradient sync still
        applies to both losses.
        """
        encoded = self.encoder(embeddings)
        transformed = self.nvq(encoded)
        quantized, quant_parts, unused_codes, tokens = self.rq(transformed)
        z_q = self.nvq.inverse(quantized)
        nuq_loss = F.mse_loss(self.nvq.inverse(transformed), encoded)
        reconstructed = self.decoder(z_q)
        if return_nuq:
            return (reconstructed, quant_parts, int(unused_codes), tokens, nuq_loss)
        return reconstructed, quant_parts, int(unused_codes), tokens

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, *, infer_use_sk: bool = False) -> torch.Tensor:
        encoded = self.encoder(embeddings)
        transformed = self.nvq(encoded)
        _, _, _, tokens = self.rq(transformed, infer_use_sk=infer_use_sk)
        return tokens

    @torch.no_grad()
    def restart_dead_codes(self, embeddings: torch.Tensor) -> int:
        """CARD anti-collapse guard: revive empty codes at an epoch boundary.

        The Kumaraswamy space is bounded; a code that leaves the data range gets
        no gradient and can never return. Replacing empty entries with current
        residual samples keeps every level's assignment informative. Hard nearest,
        the residual chain, STE and the losses are untouched.
        """
        encoded = self.encoder(embeddings)
        residual = self.nvq(encoded)
        revived = 0
        for layer in self.rq.vq_layers:
            distances = layer._distances(residual)
            codes = distances.argmin(dim=-1)
            counts = torch.bincount(codes, minlength=layer.n_embed)
            dead = torch.nonzero(counts == 0, as_tuple=False).flatten()
            if len(dead):
                picks = torch.randint(0, residual.shape[0], (len(dead),),
                                      device=residual.device)
                layer.embed.weight.data[dead] = residual[picks]
                revived += int(len(dead))
                codes = layer._distances(residual).argmin(dim=-1)
            residual = residual - layer.embed_code(codes)
        return revived

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor) -> None:
        encoded = self.encoder(embeddings)
        transformed = self.nvq(encoded)
        self.rq.init_codebook(transformed, embeddings.device)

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
