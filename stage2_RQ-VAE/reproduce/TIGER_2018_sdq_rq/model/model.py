"""Standalone RecBole3.0-compatible RQ-VAE wrapper for HG-Rec."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import build_loss, reconstruction_loss

from .layers import MLP, RQLayer
from .rot import RotationSTE
from .sdq import SDQQuantizer


class RQVAE(nn.Module):
    """Encode semantic item embeddings into residual-quantized integer SIDs."""

    def __init__(self, config: Any, *, in_dim: int, distance=None, graph_features=None):
        super().__init__()
        self.config = config
        hidden_sizes = tuple(int(size) for size in config.hidden_sizes)
        self.encoder_sizes = (int(in_dim), *hidden_sizes, int(config.codebook_dim))
        self.encoder = MLP(list(self.encoder_sizes), dropout=float(config.dropout))
        # The metric comes from the caller; the model does not choose one.
        self.vq_type = str(config.vq_type)
        if self.vq_type == "sdq":
            if graph_features is None:
                raise ValueError("SDQ requires Stage-1 graph features")
            self.rq = SDQQuantizer(
                list(config.codebook_size), int(config.codebook_dim), graph_features,
                beta=float(config.beta),
                sk_epsilons=[0.0] * (len(config.codebook_size) - 1) + [float(config.sk_epsilon)],
                sk_iters=int(config.sk_iters), knn_topk=5, solver="dopri5")
        else:
            self.rq = RQLayer(config, distance=distance)
        self.decoder = MLP(list(self.encoder_sizes[::-1]), dropout=float(config.dropout))

    def forward(self, embeddings: torch.Tensor,
                item_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, list, int, torch.Tensor]:
        """Return the reconstruction, the per-level loss parts, unused codes, tokens.

        The parts are `(commitment, codebook)` pairs, one per residual level; the
        model does not turn them into a scalar. That is `losses/quantization.py`.
        """
        encoded = self.encoder(embeddings)
        if self.vq_type == "sdq":
            if item_ids is None:
                raise ValueError("SDQ forward requires the current item ids for its local graph")
            quantized, quant_loss, unused_codes, tokens = self.rq(encoded, item_ids)
            reconstructed = F.normalize(self.decoder(quantized), dim=-1)
            return reconstructed, quant_loss, int(unused_codes), tokens

        quantized, quant_parts, unused_codes, tokens = self.rq(encoded)
        # Issue #666: the decoder sees the cumulative hard Q and the author's
        # single stop-gradient rotation + scale carries the reconstruction VJP.
        # The per-level residual chain keeps its forward role but adds no
        # parallel reconstruction gradient; the commitment/codebook losses
        # keep their own graphs, and hard selection/SID are untouched.
        reconstructed = self.decoder(RotationSTE.apply(encoded, quantized.detach()))
        return reconstructed, quant_parts, int(unused_codes), tokens

    @torch.no_grad()
    def get_indices(self, embeddings: torch.Tensor, item_ids: torch.Tensor | None = None,
                    *, infer_use_sk: bool = False) -> torch.Tensor:
        encoded = self.encoder(embeddings)
        if self.vq_type == "sdq":
            if item_ids is None:
                raise ValueError("SDQ get_indices requires item ids")
            _, _, _, tokens = self.rq(encoded, item_ids)
        else:
            _, _, _, tokens = self.rq(encoded, infer_use_sk=infer_use_sk)
        return tokens

    @torch.no_grad()
    def init_codebook(self, embeddings: torch.Tensor,
                      item_ids: torch.Tensor | None = None) -> None:
        encoded = self.encoder(embeddings)
        if self.vq_type == "sdq":
            if item_ids is None:
                raise ValueError("SDQ init_codebook requires item ids")
            self.rq.init_codebook(encoded, item_ids)
        else:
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
