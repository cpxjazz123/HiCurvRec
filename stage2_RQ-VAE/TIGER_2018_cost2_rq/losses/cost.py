"""CoST Eq. (4)/(5) (issue #403): in-batch contrastive between item content and decoder outputs.

The logits compare every item's content vector with every in-batch decoder output; the
diagonal (the same item) is the positive. The cosine similarity and the temperature are
those recorded for the paper's section 3.1 (temperature 0.1).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

NAME = "cost"
DESCRIPTION = "in-batch cosine contrastive between the content vector and the decoder outputs"
TEMPERATURE = 0.1


def cost_contrastive(reconstructed: torch.Tensor, target: torch.Tensor,
                     temperature: float = TEMPERATURE) -> torch.Tensor:
    z = F.normalize(reconstructed, dim=-1)
    x = F.normalize(target, dim=-1)
    logits = x @ z.t() / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(logits, labels)
