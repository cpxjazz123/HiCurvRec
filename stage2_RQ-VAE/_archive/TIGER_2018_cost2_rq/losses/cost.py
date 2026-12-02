"""CoST contrastive reconstruction (arXiv 2404.14774 §3.1, Eq. 4/5).

L_cl = -log( exp(<x_0, x_hat_0> / tau) / sum_i exp(<x_0, x_hat_i> / tau) )

where <> is the cosine similarity, the numerator pairs item 0's content input
with its own decoder output and the denominator runs over every decoder output
in the batch.  Eq. 5 replaces the reconstruction MSE with this term; the
residual-quantisation objective is kept.  tau = 0.1 (paper §4).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

COST_TEMPERATURE = 0.1


def cost_reconstruction_loss(x: torch.Tensor, x_hat: torch.Tensor,
                             temperature: float = COST_TEMPERATURE) -> torch.Tensor:
    content = F.normalize(x, dim=-1)
    reconstructed = F.normalize(x_hat, dim=-1)
    logits = (content @ reconstructed.t()) / float(temperature)
    labels = torch.arange(content.shape[0], device=content.device)
    return F.cross_entropy(logits, labels)
