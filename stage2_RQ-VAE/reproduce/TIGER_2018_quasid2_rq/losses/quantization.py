"""The quantisation term: the codebook's own objective, per level and averaged.

`VQLayer` reports one pair per residual level, `(commitment, codebook)`, where
commitment is the term whose gradient reaches the encoder and codebook the one whose
gradient reaches the codebook entry. This module turns those pairs into the single
scalar the training loop sees.

The baseline's weighting (RecBole3.0, kept for the frozen numbers) is

    Q + beta * C        C = MSE(x, sg[q])   moves the encoder
                        Q = MSE(q, sg[x])   moves the codebook

Note where beta sits: on the commitment term. That is not the common VQ-VAE ordering
(which weights the codebook term), and it is written down here so nobody re-derives it
from the letters C and Q.

EMA / SimVQ have no gradient term for the codebook -- the entries are an exponential
moving average -- so their pair is `(C, None)` and the level scores `beta * C`.
"""

from __future__ import annotations

import torch

from .codebook import codebook_loss
from .commitment import commitment_loss

NAME = "quantization"
SPEC = {"form": "per_item_layer_sum"}
DESCRIPTION = "per-item squared L2, summed over levels and averaged over the batch"


def quantization_loss(
    latent: torch.Tensor,
    quantized: torch.Tensor,
    beta: float,
    *,
    codebook_term: bool = True,
) -> torch.Tensor:
    """One level's codebook objective, one value per item.

    `codebook_term=False` is the EMA/SimVQ shape: the entries move by EMA, so only the
    commitment term is left, weighted by `beta` exactly as the baseline did.
    """
    commitment = commitment_loss(latent, quantized)
    if not codebook_term:
        return beta * commitment
    return codebook_loss(latent, quantized) + beta * commitment


def quantization_total(parts, beta: float):
    """Sum the levels and average the batch, as QuaSID Eq. (5b).

    Each pair holds per-item squared L2 values (shape `(B,)`); the levels are summed
    and the items are averaged. `codebook` is None for the EMA variant, which has no
    gradient term for the entries.
    """
    total = None
    for commitment, codebook in parts:
        term = beta * commitment if codebook is None else codebook + beta * commitment
        total = term if total is None else total + term
    if total is None:
        raise ValueError("the quantiser returned no levels to score")
    return total.mean()
