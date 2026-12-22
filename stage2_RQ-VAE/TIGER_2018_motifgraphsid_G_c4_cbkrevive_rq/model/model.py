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

    def forward(self, embeddings: torch.Tensor, return_quantized: bool = False):
        """Return the reconstruction, the per-level loss parts, unused codes, tokens.

        The parts are `(commitment, codebook)` pairs, one per residual level; the
        model does not turn them into a scalar. That is `losses/quantization.py`.
        ``return_quantized=True`` appends the public cumulative hard-quantized
        tensor (the existing STE path) while keeping the default four-tuple intact.
        """
        encoded = self.encoder(embeddings)
        quantized, quant_parts, unused_codes, tokens = self.rq(encoded)
        reconstructed = self.decoder(quantized)
        base = (reconstructed, quant_parts, int(unused_codes), tokens)
        if return_quantized:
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

    @torch.no_grad()
    def revive_dead_codes(self, embeddings: torch.Tensor, epoch: int = 0) -> list[dict]:
        """Revive zero-assignment VQ entries using current training residuals.

        Issue #1210 mechanism: for each residual level, entries with zero
        assignments are replaced with the current residual latent of a distinct
        training item selected deterministically from high-frequency buckets.
        Only dead entries are touched; assignment rule and objective are
        unchanged.  Caller runs this on rank 0 and broadcasts the codebooks.
        """
        del epoch  # deterministic selection uses item ids, not a random epoch seed
        encoded = self.encoder(embeddings)
        residual = encoded
        report: list[dict] = []
        for index, layer in enumerate(self.rq.vq_layers):
            distances = layer._distances(residual)
            assignments = distances.argmin(dim=1)
            counts = torch.bincount(assignments.cpu(), minlength=layer.n_embed)
            dead = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
            before_used = int((counts > 0).sum().item())
            chosen: list[int] = []
            if dead:
                assignment_counts = counts[assignments.cpu()]
                residual_norms = torch.linalg.vector_norm(residual, dim=1)
                # Prefer nonzero current residuals so a revived vector is
                # actually selected (a zero residual vector cannot identify a
                # code among zero/identical vectors).
                order = sorted(
                    range(len(assignments)),
                    key=lambda item: (
                        0 if float(residual_norms[item]) > 1e-12 else 1,
                        -int(assignment_counts[item]),
                        -float(residual_norms[item]),
                        item,
                    ),
                )
                chosen = order[:len(dead)]
                for code_id, item_index in zip(dead, chosen):
                    layer.embed.weight.data[code_id].copy_(residual[item_index])
                distances = layer._distances(residual)
                assignments = distances.argmin(dim=1)
                counts_after = torch.bincount(
                    assignments.cpu(), minlength=layer.n_embed)
                revived_used = int((counts_after[dead] > 0).sum().item())
            else:
                counts_after = counts
                revived_used = 0
            residual = residual - layer.embed.weight[assignments]
            report.append({
                "layer": index + 1,
                "before_used": before_used,
                "dead_before": len(dead),
                "revived": len(dead),
                "revived_used": revived_used,
                "after_used": int((counts_after > 0).sum().item()),
                "after_dead": int((counts_after == 0).sum().item()),
                "after_max_bucket": int(counts_after.max().item()),
            })
        return report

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
